/*
 * Copyright 2026
 */
// SPDX-License-Identifier: Apache-2.0

#include "BarcodeLocalizer.h"

#include "BarcodeData.h"
#include "BinaryBitmap.h"
#include "BitMatrix.h"
#include "GlobalHistogramBinarizer.h"
#include "HybridBinarizer.h"
#include "MultiFormatReader.h"
#include "Pattern.h"
#include "SymbologyIdentifier.h"
#include "ZXAlgorithms.h"
#include "ZXConfig.h"
#ifdef ZXING_ENABLE_1D
#include "oned/ODCode128Patterns.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <numbers>
#include <vector>

namespace ZXing {

namespace {

struct ROICandidate
{
	float cx = 0, cy = 0;               // center in full-image pixel coords
	float halfU = 0, halfV = 0;         // padded half-extents along primary (scan) and perpendicular axes
	float coreHalfU = 0, coreHalfV = 0; // unpadded component half-extents (for exact duplicate detection)
	float angleRad = 0;                 // dominant gradient angle (scan direction)
	float coherence = 0;                // 0 = isotropic (2D), 1 = anisotropic (1D / PDF417)
	float score = 0;
	bool isAnisotropic = false;
	bool isStacked = false;             // dense rectangular PDF417 candidate (lower gx/gy ratio than 1D)
};

static inline uint8_t SampleBilinear(const ImageView& iv, float fx, float fy, uint8_t border = 240)
{
	if (fx < 0.0f || fy < 0.0f || fx >= float(iv.width() - 1) || fy >= float(iv.height() - 1))
		return border;
	const int x0 = static_cast<int>(fx);
	const int y0 = static_cast<int>(fy);
	const float tx = fx - x0;
	const float ty = fy - y0;
	const uint8_t* r0 = iv.data(x0, y0);
	const uint8_t* r1 = iv.data(x0, y0 + 1);
	const float v0 = r0[0] + tx * (r0[1] - r0[0]);
	const float v1 = r1[0] + tx * (r1[1] - r1[0]);
	return static_cast<uint8_t>(std::clamp(static_cast<int>(v0 + ty * (v1 - v0) + 0.5f), 0, 255));
}

// Structure-tensor block analysis directly on full-res image (strided sampling avoids box-blur aliasing of 2-3px bars!)
static std::vector<ROICandidate> FindBarcodeROIs(const ImageView& iv)
{
	const int w = iv.width();
	const int h = iv.height();
	if (w < 64 || h < 64 || iv.pixStride() != 1)
		return {};

	// Sample every `step` pixels on full-res image (preserves narrow 2-3px bars without box-blur aliasing!)
	// On 300+ DPI A4/Letter pages (maxDim >= 3100), use gradStep = 2 so wider 4-8px bars don't fall between samples.
	const int maxDim = std::max(w, h);
	const int step = maxDim > 1400 ? 2 : 1;
	const int gradStep = maxDim >= 3100 ? 2 : 1;
	const int cellPx = (maxDim > 1400) ? 24 : 16; // cell size in full-image pixels
	const int cw = w / cellPx;
	const int ch = h / cellPx;
	if (cw < 4 || ch < 4)
		return {};

	struct Cell
	{
		float jxx = 0, jxy = 0, jyy = 0;
		float coherence = 0;
		float energy = 0;
		float oscillation = 0;
		float angle = 0;
		uint8_t kind = 0; // 0 = bg, 1 = anisotropic (1D/PDF417), 2 = isotropic/dense (2D/PDF417 interior)
	};

	std::vector<Cell> cells(static_cast<size_t>(cw) * ch);

	// 1. Compute per-cell gradient structure tensor + oscillation + edge density directly on full-res luminance
	for (int cy = 0; cy < ch; ++cy) {
		const int y0 = std::max(gradStep, cy * cellPx);
		const int y1 = std::min(h - gradStep, (cy + 1) * cellPx);
		for (int cx = 0; cx < cw; ++cx) {
			const int x0 = std::max(gradStep, cx * cellPx);
			const int x1 = std::min(w - gradStep, (cx + 1) * cellPx);

			float jxx = 0, jxy = 0, jyy = 0;
			float sumGx = 0, sumGy = 0, sumAbs = 0;
			int edgePx = 0;
			int totalPx = 0;
			uint8_t minV = 255, maxV = 0;

			for (int y = y0; y < y1; y += step) {
				const uint8_t* rm = iv.data(0, y - gradStep);
				const uint8_t* rc = iv.data(0, y);
				const uint8_t* rp = iv.data(0, y + gradStep);
				for (int x = x0; x < x1; x += step) {
					const uint8_t v = rc[x];
					if (v < minV) minV = v;
					if (v > maxV) maxV = v;
					// Isotropic 3x3 Scharr gradient (eliminates 4-9 deg angular bias at 15/30/60 deg!)
					const int xm = x - gradStep, xp = x + gradStep;
					const float gx = (3 * (int(rm[xp]) - int(rm[xm])) + 10 * (int(rc[xp]) - int(rc[xm])) +
									  3 * (int(rp[xp]) - int(rp[xm]))) *
									 (1.0f / 16.0f);
					const float gy = (3 * (int(rp[xm]) - int(rm[xm])) + 10 * (int(rp[x]) - int(rm[x])) +
									  3 * (int(rp[xp]) - int(rm[xp]))) *
									 (1.0f / 16.0f);
					const float mag = std::abs(gx) + std::abs(gy);
					jxx += gx * gx;
					jxy += gx * gy;
					jyy += gy * gy;
					sumGx += gx;
					sumGy += gy;
					sumAbs += mag;
					if (mag > 18.0f)
						++edgePx;
					++totalPx;
				}
			}

			if (totalPx == 0 || int(maxV) - int(minV) < 35)
				continue;

			const float trace = jxx + jyy;
			const float avgEnergy = trace / totalPx;
			if (avgEnergy < 260.0f)
				continue;

			// Reject single straight edges (table lines, page frames, sticker edges)
			// where gradients don't oscillate back and forth
			const float netMag = std::abs(sumGx) + std::abs(sumGy);
			const float oscillation = 1.0f - (netMag / (sumAbs + 1.0f));
			if (oscillation < 0.48f)
				continue;

			const float diff = jxx - jyy;
			const float disc = std::hypot(diff, 2.0f * jxy);
			const float coherence = disc / (trace + 1e-5f);

			auto& cell = cells[static_cast<size_t>(cy) * cw + cx];
			cell.jxx = jxx;
			cell.jxy = jxy;
			cell.jyy = jyy;
			cell.coherence = coherence;
			cell.energy = avgEnergy;
			cell.oscillation = oscillation;
			cell.angle = 0.5f * std::atan2(2.0f * jxy, diff); // in [-pi/2, pi/2]

			const int minIsoEdgePct = (maxDim >= 2600) ? 30 : 40;
			if (coherence >= 0.56f && edgePx >= totalPx * 22 / 100) {
				cell.kind = 1; // strongly directional (1D / tall PDF417 / MicroPDF417)
			} else if (coherence < 0.56f && oscillation >= 0.65f && edgePx >= totalPx * minIsoEdgePct / 100 && avgEnergy >= 1100.0f) {
				cell.kind = 2; // high-density high-contrast 2D matrix or dense stacked PDF417 (KV)
			}
		}
	}

	// 2. Keep only spatially consistent cells (reject isolated noise & sparse text strokes)
	std::vector<uint8_t> activeAniso(cells.size(), 0);
	std::vector<uint8_t> activeDense(cells.size(), 0);
	auto angleCompatible = [](float a1, float a2, float tolRad) {
		float d = std::abs(a1 - a2);
		if (d > float(std::numbers::pi) * 0.5f)
			d = float(std::numbers::pi) - d;
		return d < tolRad;
	};

	auto isDenseCell = [&](int idx) -> bool {
		const auto& c = cells[idx];
		return c.kind == 2 || (c.kind == 1 && c.oscillation >= 0.65f && c.energy >= 1100.0f);
	};

	for (int y = 0; y < ch; ++y) {
		for (int x = 0; x < cw; ++x) {
			const int idx = y * cw + x;
			const uint8_t k = cells[idx].kind;
			if (!k)
				continue;
			if (k == 1) {
				int compatNbrs = 0;
				for (int dy = -1; dy <= 1; ++dy) {
					const int ny = y + dy;
					if (ny < 0 || ny >= ch)
						continue;
					for (int dx = -1; dx <= 1; ++dx) {
						const int nx = x + dx;
						if ((dx == 0 && dy == 0) || nx < 0 || nx >= cw)
							continue;
						const int nidx = ny * cw + nx;
						if (cells[nidx].kind == 1 && angleCompatible(cells[idx].angle, cells[nidx].angle, 0.30f))
							++compatNbrs;
					}
				}
				if (compatNbrs >= 2)
					activeAniso[idx] = 1;
			}
			if (isDenseCell(idx)) {
				int denseNbrs = 0;
				for (int dy = -1; dy <= 1; ++dy) {
					const int ny = y + dy;
					if (ny < 0 || ny >= ch)
						continue;
					for (int dx = -1; dx <= 1; ++dx) {
						const int nx = x + dx;
						if ((dx == 0 && dy == 0) || nx < 0 || nx >= cw)
							continue;
						if (isDenseCell(ny * cw + nx))
							++denseNbrs;
					}
				}
				if (denseNbrs >= (cells[idx].energy >= 1600.0f ? 2 : 3))
					activeDense[idx] = 1;
			}
		}
	}

	// 3. Two-pass connected-component clustering:
	//    Pass A: strict directional (1D + high-coherence PDF417) with 2-cell bridging
	//    Pass B: unified dense blocks (unifies PDF417 kind=1 guards + kind=2 interior into one full-width rectangle, plus 2D matrices!)
	std::vector<ROICandidate> anisoCands, stackedCands, isoCands;
	std::vector<int> queue;
	queue.reserve(256);
	const float cellSizeFull = float(cellPx);
	const float pageArea = float(w) * float(h);

	// Pass A: strict anisotropic 1D / tall PDF417
	{
		std::vector<int> visited(cells.size(), 0);
		for (int sy = 0; sy < ch; ++sy) {
			for (int sx = 0; sx < cw; ++sx) {
				const int startIdx = sy * cw + sx;
				if (!activeAniso[startIdx] || visited[startIdx])
					continue;
				queue.clear();
				queue.push_back(startIdx);
				visited[startIdx] = 1;

				double sumJxx = 0, sumJxy = 0, sumJyy = 0, sumEnergy = 0;
				std::vector<PointI> compCells;
				compCells.reserve(64);
				for (size_t qi = 0; qi < queue.size(); ++qi) {
					const int idx = queue[qi];
					const int cx = idx % cw, cy = idx / cw;
					const auto& c = cells[idx];
					compCells.push_back({cx, cy});
					sumJxx += c.jxx;
					sumJxy += c.jxy;
					sumJyy += c.jyy;
					sumEnergy += c.energy;
					for (int dy = -2; dy <= 2; ++dy) {
						const int ny = cy + dy;
						if (ny < 0 || ny >= ch)
							continue;
						for (int dx = -2; dx <= 2; ++dx) {
							const int nx = cx + dx;
							if ((dx == 0 && dy == 0) || nx < 0 || nx >= cw)
								continue;
							const int nidx = ny * cw + nx;
							if (visited[nidx] || !activeAniso[nidx])
								continue;
							if (!angleCompatible(c.angle, cells[nidx].angle, 0.32f))
								continue;
							visited[nidx] = 1;
							queue.push_back(nidx);
						}
					}
				}

				const int nCells = Size(compCells);
				if (nCells < 6)
					continue;
				const double trace = sumJxx + sumJyy;
				const double diff = sumJxx - sumJyy;
				const double disc = std::hypot(diff, 2.0 * sumJxy);
				const float compCoherence = static_cast<float>(disc / (trace + 1e-5));
				if (compCoherence < 0.52f)
					continue;
				const float rotAngle = static_cast<float>(0.5 * std::atan2(2.0 * sumJxy, diff));
				const float ca = std::cos(rotAngle), sa = std::sin(rotAngle);

				float minU = 1e9f, maxU = -1e9f, minV = 1e9f, maxV = -1e9f;
				for (const auto& pt : compCells) {
					const float fx = (pt.x + 0.5f) * cellSizeFull;
					const float fy = (pt.y + 0.5f) * cellSizeFull;
					const float u = fx * ca + fy * sa;
					const float v = -fx * sa + fy * ca;
					minU = std::min(minU, u);
					maxU = std::max(maxU, u);
					minV = std::min(minV, v);
					maxV = std::max(maxV, v);
				}
				const float widthU = (maxU - minU) + cellSizeFull;
				const float heightV = (maxV - minV) + cellSizeFull;
				if (std::max(widthU, heightV) < 60.0f || std::min(widthU, heightV) < 22.0f)
					continue;
				if (widthU * heightV > pageArea * 0.45f)
					continue;
				const float fillRatio = (nCells * cellSizeFull * cellSizeFull) / std::max(1.0f, widthU * heightV);
				if (fillRatio < 0.35f || heightV > widthU * 1.8f)
					continue;

				const float padU = (widthU >= 220.0f && heightV >= 110.0f && compCoherence >= 0.55f)
									   ? std::max(64.0f, widthU * 0.24f)
									   : std::max(48.0f, widthU * 0.20f);
				const float padV = std::max(32.0f, heightV * 0.28f);
				const float midU = 0.5f * (minU + maxU);
				const float midV = 0.5f * (minV + maxV);

				ROICandidate cand;
				cand.cx = midU * ca - midV * sa;
				cand.cy = midU * sa + midV * ca;
				cand.coreHalfU = 0.5f * widthU;
				cand.coreHalfV = 0.5f * heightV;
				cand.halfU = std::min(0.5f * widthU + padU, float(maxDim) * 0.5f);
				cand.halfV = std::min(0.5f * heightV + padV, float(maxDim) * 0.5f);
				cand.angleRad = rotAngle;
				cand.coherence = compCoherence;
				cand.isAnisotropic = true;
				cand.isStacked = false;
				cand.score = static_cast<float>(sumEnergy / nCells) * std::sqrt(float(nCells)) * (1.0f + compCoherence);
				anisoCands.push_back(cand);
			}
		}
	}

	// Pass B: unified dense blocks (KV/medium/small PDF417 + 2D matrix symbols)
	{
		std::vector<int> visited(cells.size(), 0);
		for (int sy = 0; sy < ch; ++sy) {
			for (int sx = 0; sx < cw; ++sx) {
				const int startIdx = sy * cw + sx;
				if (!activeDense[startIdx] || visited[startIdx])
					continue;
				queue.clear();
				queue.push_back(startIdx);
				visited[startIdx] = 1;

				double sumJxx = 0, sumJxy = 0, sumJyy = 0, sumEnergy = 0;
				int kind2Count = 0;
				std::vector<PointI> compCells;
				compCells.reserve(64);
				for (size_t qi = 0; qi < queue.size(); ++qi) {
					const int idx = queue[qi];
					const int cx = idx % cw, cy = idx / cw;
					const auto& c = cells[idx];
					compCells.push_back({cx, cy});
					if (c.kind == 2)
						++kind2Count;
					sumJxx += c.jxx;
					sumJxy += c.jxy;
					sumJyy += c.jyy;
					sumEnergy += c.energy;
					for (int dy = -1; dy <= 1; ++dy) {
						const int ny = cy + dy;
						if (ny < 0 || ny >= ch)
							continue;
						for (int dx = -1; dx <= 1; ++dx) {
							const int nx = cx + dx;
							if ((dx == 0 && dy == 0) || nx < 0 || nx >= cw)
								continue;
							const int nidx = ny * cw + nx;
							if (visited[nidx] || !activeDense[nidx])
								continue;
							visited[nidx] = 1;
							queue.push_back(nidx);
						}
					}
				}

				const int nCells = Size(compCells);
				if (nCells < 4 || kind2Count == 0)
					continue;
				const double trace = sumJxx + sumJyy;
				const double diff = sumJxx - sumJyy;
				const double disc = std::hypot(diff, 2.0 * sumJxy);
				const float compCoherence = static_cast<float>(disc / (trace + 1e-5));
				const float compAngle = static_cast<float>(0.5 * std::atan2(2.0 * sumJxy, diff));

				// Skip pure 1D barcodes already covered by Pass A
				if (compCoherence >= 0.58f && kind2Count * 5 < nCells)
					continue;

				// PCA orientation of cell coordinates -> exact OBB at any tilt angle (0..180 deg)
				double mx = 0, my = 0;
				for (const auto& pt : compCells) {
					mx += pt.x;
					my += pt.y;
				}
				mx /= nCells;
				my /= nCells;
				double sxx = 0, sxy = 0, syy = 0;
				for (const auto& pt : compCells) {
					double dx = pt.x - mx;
					double dy = pt.y - my;
					sxx += dx * dx;
					sxy += dx * dy;
					syy += dy * dy;
				}
				const float pcaAngle = static_cast<float>(0.5 * std::atan2(2.0 * sxy, sxx - syy));
				const float pcaCa = std::cos(pcaAngle), pcaSa = std::sin(pcaAngle);
				float pMinU = 1e9f, pMaxU = -1e9f, pMinV = 1e9f, pMaxV = -1e9f;
				for (const auto& pt : compCells) {
					const float fx = (pt.x + 0.5f) * cellSizeFull;
					const float fy = (pt.y + 0.5f) * cellSizeFull;
					const float u = fx * pcaCa + fy * pcaSa;
					const float v = -fx * pcaSa + fy * pcaCa;
					pMinU = std::min(pMinU, u);
					pMaxU = std::max(pMaxU, u);
					pMinV = std::min(pMinV, v);
					pMaxV = std::max(pMaxV, v);
				}
				const float pWidthU = (pMaxU - pMinU) + cellSizeFull;
				const float pHeightV = (pMaxV - pMinV) + cellSizeFull;
				const float pFill = (nCells * cellSizeFull * cellSizeFull) / std::max(1.0f, pWidthU * pHeightV);
				const float pAspect = std::max(pWidthU, pHeightV) / std::max(1.0f, std::min(pWidthU, pHeightV));

				bool isStacked = false;
				float rotAngle = 0.0f;
				if (((pAspect > 1.75f && pAspect <= 8.0f && compCoherence >= 0.16f) ||
					 (pAspect > 1.35f && pAspect <= 1.75f && compCoherence >= 0.35f)) &&
					pFill >= 0.45f && nCells >= 6) {
					isStacked = true;
					rotAngle = (pWidthU >= pHeightV) ? pcaAngle : (pcaAngle + float(std::numbers::pi) * 0.5f);
					if (rotAngle > float(std::numbers::pi) * 0.5f)
						rotAngle -= float(std::numbers::pi);
					if (compCoherence >= 0.35f && angleCompatible(compAngle, rotAngle, 0.21f))
						rotAngle = compAngle;
				} else {
					if (pFill < 0.48f || pAspect > 2.0f)
						continue;
					if (nCells < 8 && (sumEnergy / nCells < 2200.0 || pFill < 0.65f))
						continue;
					rotAngle = 0.0f;
				}

				const float ca = std::cos(rotAngle), sa = std::sin(rotAngle);
				float minU = 1e9f, maxU = -1e9f, minV = 1e9f, maxV = -1e9f;
				for (const auto& pt : compCells) {
					const float fx = (pt.x + 0.5f) * cellSizeFull;
					const float fy = (pt.y + 0.5f) * cellSizeFull;
					const float u = fx * ca + fy * sa;
					const float v = -fx * sa + fy * ca;
					minU = std::min(minU, u);
					maxU = std::max(maxU, u);
					minV = std::min(minV, v);
					maxV = std::max(maxV, v);
				}
				const float widthU = (maxU - minU) + cellSizeFull;
				const float heightV = (maxV - minV) + cellSizeFull;
				if (std::max(widthU, heightV) < 44.0f || std::min(widthU, heightV) < 22.0f)
					continue;
				if (widthU * heightV > pageArea * 0.45f)
					continue;

				const float padU = isStacked ? std::max(64.0f, widthU * 0.24f) : std::max(28.0f, widthU * 0.18f);
				const float padV = isStacked ? std::max(36.0f, heightV * 0.28f) : std::max(28.0f, heightV * 0.18f);
				const float midU = 0.5f * (minU + maxU);
				const float midV = 0.5f * (minV + maxV);

				ROICandidate cand;
				cand.cx = midU * ca - midV * sa;
				cand.cy = midU * sa + midV * ca;
				cand.coreHalfU = 0.5f * widthU;
				cand.coreHalfV = 0.5f * heightV;
				cand.halfU = std::min(0.5f * widthU + padU, float(maxDim) * 0.5f);
				cand.halfV = std::min(0.5f * heightV + padV, float(maxDim) * 0.5f);
				cand.angleRad = rotAngle;
				cand.coherence = compCoherence;
				cand.isAnisotropic = isStacked;
				cand.isStacked = isStacked;
				cand.score = static_cast<float>(sumEnergy / nCells) * std::sqrt(float(nCells)) *
							 (isStacked ? (1.2f + compCoherence) : 1.0f);

				if (isStacked)
					stackedCands.push_back(cand);
				else
					isoCands.push_back(cand);
			}
		}
	}

	auto cmp = [](const ROICandidate& a, const ROICandidate& b) { return a.score > b.score; };
	std::sort(anisoCands.begin(), anisoCands.end(), cmp);
	std::sort(stackedCands.begin(), stackedCands.end(), cmp);
	std::sort(isoCands.begin(), isoCands.end(), cmp);

	constexpr size_t MAX_ANISO = 10;
	constexpr size_t MAX_STACKED = 4;
	constexpr size_t MAX_ISO = 4;
	if (anisoCands.size() > MAX_ANISO)
		anisoCands.resize(MAX_ANISO);
	if (stackedCands.size() > MAX_STACKED)
		stackedCands.resize(MAX_STACKED);
	if (isoCands.size() > MAX_ISO)
		isoCands.resize(MAX_ISO);

	std::vector<ROICandidate> out;
	out.reserve(anisoCands.size() + stackedCands.size() + isoCands.size());
	out.insert(out.end(), anisoCands.begin(), anisoCands.end());
	out.insert(out.end(), stackedCands.begin(), stackedCands.end());
	out.insert(out.end(), isoCands.begin(), isoCands.end());
	return out;
}

// Warp an oriented ROI into a horizontal grayscale image
static Image WarpROI(const ImageView& fullIv, const ROICandidate& roi, int& roiW, int& roiH, uint8_t& borderLum)
{
	roiW = std::clamp(static_cast<int>(std::ceil(roi.halfU * 2.0f)), 16, 2000);
	roiH = std::clamp(static_cast<int>(std::ceil(roi.halfV * 2.0f)), 16, 2000);

	Image dst(roiW, roiH, ImageFormat::Lum);
	auto* __restrict out = const_cast<uint8_t*>(dst.data());

	const float ca = std::cos(roi.angleRad);
	const float sa = std::sin(roi.angleRad);
	const float halfW = roiW * 0.5f;
	const float halfH = roiH * 0.5f;

	// Estimate border luminance from quiet-zone edges
	uint8_t border = 240;
	{
		int sum = 0, cnt = 0;
		for (int k = -1; k <= 1; k += 2) {
			float sx = roi.cx + k * roi.halfU * 0.92f * ca;
			float sy = roi.cy + k * roi.halfU * 0.92f * sa;
			if (sx >= 0 && sy >= 0 && sx < fullIv.width() && sy < fullIv.height()) {
				sum += *fullIv.data(int(sx), int(sy));
				cnt++;
			}
		}
		if (cnt > 0)
			border = static_cast<uint8_t>(sum / cnt);
	}
	borderLum = border;

	const bool axisAligned = std::abs(roi.angleRad) < 0.015f;
	if (axisAligned) {
		const int x0 = static_cast<int>(std::lround(roi.cx - halfW));
		const int y0 = static_cast<int>(std::lround(roi.cy - halfH));
		for (int ry = 0; ry < roiH; ++ry) {
			const int sy = y0 + ry;
			uint8_t* rowDst = out + ry * roiW;
			if (sy < 0 || sy >= fullIv.height()) {
				std::fill_n(rowDst, roiW, border);
				continue;
			}
			const uint8_t* rowSrc = fullIv.data(0, sy);
			for (int rx = 0; rx < roiW; ++rx) {
				const int sx = x0 + rx;
				rowDst[rx] = (sx >= 0 && sx < fullIv.width()) ? rowSrc[sx] : border;
			}
		}
		return dst;
	}

	for (int ry = 0; ry < roiH; ++ry) {
		const float dv = (ry + 0.5f) - halfH;
		float sx = roi.cx + (-halfW + 0.5f) * ca - dv * sa;
		float sy = roi.cy + (-halfW + 0.5f) * sa + dv * ca;
		uint8_t* rowDst = out + ry * roiW;
		for (int rx = 0; rx < roiW; ++rx) {
			rowDst[rx] = SampleBilinear(fullIv, sx, sy, border);
			sx += ca;
			sy += sa;
		}
	}
	return dst;
}

static Position MapPositionToFullImage(const Position& pos, const ROICandidate& roi, int roiW, int roiH, float scaleFromRoi = 1.0f)
{
	const float ca = std::cos(roi.angleRad);
	const float sa = std::sin(roi.angleRad);
	const float halfW = roiW * 0.5f;
	const float halfH = roiH * 0.5f;
	Position mapped;
	for (int i = 0; i < 4; ++i) {
		const float du = pos[i].x / scaleFromRoi - halfW;
		const float dv = pos[i].y / scaleFromRoi - halfH;
		const float fx = roi.cx + du * ca - dv * sa;
		const float fy = roi.cy + du * sa + dv * ca;
		mapped[i] = {static_cast<int>(std::lround(fx)), static_cast<int>(std::lround(fy))};
	}
	return mapped;
}

static bool PointInsideROICore(const PointI& pt, const ROICandidate& roi, float margin = 12.0f)
{
	const float dx = float(pt.x) - roi.cx;
	const float dy = float(pt.y) - roi.cy;
	const float ca = std::cos(roi.angleRad);
	const float sa = std::sin(roi.angleRad);
	const float du = dx * ca + dy * sa;
	const float dv = -dx * sa + dy * ca;
	return std::abs(du) <= roi.coreHalfU + margin && std::abs(dv) <= roi.coreHalfV + margin;
}

static bool IsDuplicateInList(const Barcodes& list, const Barcode& r, const ROICandidate& roi)
{
	for (const auto& e : list) {
		if (e == r)
			return true;
		if (e.format() != r.format() || e.bytes() != r.bytes() || e.error() != r.error())
			continue;
		if (HaveIntersectingBoundingBoxes(e.position(), r.position()) ||
			IsInside(Center(e.position()), r.position()) || IsInside(Center(r.position()), e.position()))
			return true;
		// Same physical barcode component (e.g., Pass-1 found a single 1D scanline near bottom
		// of the bars while ROI found a scanline near top, or Pass-1 found top rows of a PDF417)
		if (PointInsideROICore(Center(e.position()), roi))
			return true;
	}
	return false;
}

static bool AlreadyCoveredByExisting(const ROICandidate& roi, const Barcodes& existing)
{
	PointI center{static_cast<int>(std::lround(roi.cx)), static_cast<int>(std::lround(roi.cy))};
	for (const auto& b : existing) {
		const auto& p = b.position();
		int minX = std::min({p[0].x, p[1].x, p[2].x, p[3].x}) - 10;
		int maxX = std::max({p[0].x, p[1].x, p[2].x, p[3].x}) + 10;
		int minY = std::min({p[0].y, p[1].y, p[2].y, p[3].y}) - 10;
		int maxY = std::max({p[0].y, p[1].y, p[2].y, p[3].y}) + 10;
		if (center.x >= minX && center.x <= maxX && center.y >= minY && center.y <= maxY)
			return true;
	}
	return false;
}

// Local adaptive 1D + Sauvola 2D binarizer for hard ROIs (tinted, shadowed, blurred)
class LocalAdaptiveROIBinarizer : public BinaryBitmap
{
	float _sauvolaK;
	int _windowRadius;

public:
	LocalAdaptiveROIBinarizer(const ImageView& buffer, float sauvolaK = 0.2f, int windowRadius = 12)
		: BinaryBitmap(buffer), _sauvolaK(sauvolaK), _windowRadius(windowRadius)
	{}

	bool getPatternRow(int row, int rotation, PatternRow& res) const override
	{
		auto buf = _buffer.rotated(rotation);
		const int w = buf.width();
		if (w < 8)
			return false;

		ZX_THREAD_LOCAL std::vector<uint8_t> line;
		ZX_THREAD_LOCAL std::vector<int> prefixSum;
		ZX_THREAD_LOCAL std::vector<uint8_t> bin;

		line.resize(w);
		const uint8_t* src = buf.data(0, row);
		const int stride = buf.pixStride();
		if (stride == 1) {
			std::copy_n(src, w, line.data());
		} else {
			for (int x = 0; x < w; ++x)
				line[x] = src[x * stride];
		}

		// Sliding-window local threshold along the 1D scanline (immune to page background / shadows / tinted stickers)
		const int R = std::clamp(w / 14, 10, 40);
		prefixSum.resize(w + 1);
		prefixSum[0] = 0;
		for (int x = 0; x < w; ++x)
			prefixSum[x + 1] = prefixSum[x] + line[x];

		bin.resize(w);
		for (int x = 0; x < w; ++x) {
			const int x0 = std::max(0, x - R);
			const int x1 = std::min(w, x + R + 1);
			const int localMean = (prefixSum[x1] - prefixSum[x0]) / (x1 - x0);
			int val = line[x];
			if (x > 0 && x + 1 < w)
				val = (4 * val - int(line[x - 1]) - int(line[x + 1])) / 2;
			bin[x] = (val <= localMean - 4) ? BitMatrix::SET_V : BitMatrix::UNSET_V;
		}

		GetPatternRow(Range(bin), res);
		return true;
	}

	std::shared_ptr<const BitMatrix> getBlackMatrix() const override
	{
		const int w = width();
		const int h = height();
		auto matrix = std::make_shared<BitMatrix>(w, h);

		std::vector<int64_t> sat(static_cast<size_t>(w + 1) * (h + 1), 0);
		std::vector<int64_t> satSq(static_cast<size_t>(w + 1) * (h + 1), 0);
		const int stride = w + 1;

		for (int y = 0; y < h; ++y) {
			const uint8_t* row = _buffer.data(0, y);
			int64_t rs = 0, rsq = 0;
			int64_t* prevS = sat.data() + static_cast<size_t>(y) * stride;
			int64_t* curS = prevS + stride;
			int64_t* prevSq = satSq.data() + static_cast<size_t>(y) * stride;
			int64_t* curSq = prevSq + stride;
			for (int x = 0; x < w; ++x) {
				const int64_t v = row[x];
				rs += v;
				rsq += v * v;
				curS[x + 1] = prevS[x + 1] + rs;
				curSq[x + 1] = prevSq[x + 1] + rsq;
			}
		}

		const int R = std::clamp(_windowRadius, 6, std::max(6, std::min(w, h) / 4));
		for (int y = 0; y < h; ++y) {
			const int y0 = std::max(0, y - R);
			const int y1 = std::min(h, y + R + 1);
			const uint8_t* src = _buffer.data(0, y);
			auto* dst = matrix->row(y).begin();
			for (int x = 0; x < w; ++x) {
				const int x0 = std::max(0, x - R);
				const int x1 = std::min(w, x + R + 1);
				const int area = (x1 - x0) * (y1 - y0);
				const int64_t sum = sat[y1 * stride + x1] - sat[y0 * stride + x1] - sat[y1 * stride + x0] + sat[y0 * stride + x0];
				const int64_t sumSq =
					satSq[y1 * stride + x1] - satSq[y0 * stride + x1] - satSq[y1 * stride + x0] + satSq[y0 * stride + x0];
				const float mean = float(sum) / area;
				const float var = std::max(0.0f, float(sumSq) / area - mean * mean);
				const float stddev = std::sqrt(var);
				const float thr = mean * (1.0f + _sauvolaK * (stddev / 128.0f - 1.0f));
				dst[x] = (float(src[x]) <= thr && stddev > 5.0f) ? BitMatrix::SET_V : BitMatrix::UNSET_V;
			}
		}
		return matrix;
	}
};

// Fast O(W*H) separable box-blur unsharp mask using running sums
static Image UnsharpMaskROI(const ImageView& src, int radius = 2, float amount = 2.0f)
{
	const int w = src.width();
	const int h = src.height();
	std::vector<uint8_t> tmp(static_cast<size_t>(w) * h);
	Image dst(w, h, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());

	for (int y = 0; y < h; ++y) {
		const uint8_t* r = src.data(0, y);
		uint8_t* t = tmp.data() + static_cast<size_t>(y) * w;
		int sum = 0, cnt = 0;
		for (int k = 0; k <= std::min(w - 1, radius); ++k) {
			sum += r[k];
			++cnt;
		}
		for (int x = 0; x < w; ++x) {
			t[x] = static_cast<uint8_t>(sum / cnt);
			if (x + radius + 1 < w) {
				sum += r[x + radius + 1];
				++cnt;
			}
			if (x - radius >= 0) {
				sum -= r[x - radius];
				--cnt;
			}
		}
	}
	for (int y = 0; y < h; ++y) {
		const uint8_t* r = src.data(0, y);
		uint8_t* o = out + static_cast<size_t>(y) * w;
		const int y0 = std::max(0, y - radius);
		const int y1 = std::min(h - 1, y + radius);
		const int cnt = y1 - y0 + 1;
		for (int x = 0; x < w; ++x) {
			int sum = 0;
			for (int k = y0; k <= y1; ++k)
				sum += tmp[static_cast<size_t>(k) * w + x];
			const float blurred = float(sum) / cnt;
			const float sharp = r[x] + amount * (r[x] - blurred);
			o[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(sharp + 0.5f), 0, 255));
		}
	}
	return dst;
}

// Build a sharpness-weighted composite 1D barcode image to defeat partial blur / local smudges
static Image SharpnessComposite1DROI(const ImageView& src, bool deconvolve1D = false)
{
	const int w = src.width();
	const int h = src.height();
	if (w < 32 || h < 16)
		return {};

	std::vector<float> sharp(static_cast<size_t>(w) * h, 0.0f);
	for (int y = 0; y < h; ++y) {
		const uint8_t* r = src.data(0, y);
		float* s = sharp.data() + static_cast<size_t>(y) * w;
		for (int x = 1; x < w - 1; ++x) {
			float gx = float(int(r[x + 1]) - int(r[x - 1]));
			s[x] = gx * gx;
		}
	}

	std::vector<float> smoothSharp(static_cast<size_t>(w) * h, 0.0f);
	constexpr int SR = 10;
	for (int y = 0; y < h; ++y) {
		const float* s = sharp.data() + static_cast<size_t>(y) * w;
		float* o = smoothSharp.data() + static_cast<size_t>(y) * w;
		float acc = 0;
		for (int x = 0; x < std::min(w, SR + 1); ++x)
			acc += s[x];
		for (int x = 0; x < w; ++x) {
			o[x] = acc;
			if (x + SR + 1 < w)
				acc += s[x + SR + 1];
			if (x - SR >= 0)
				acc -= s[x - SR];
		}
	}

	const int yBeg = h / 5;
	const int yEnd = std::max(yBeg + 1, h - h / 5);
	const int yMid = (yBeg + yEnd) / 2;

	// Estimate any small residual skew (dx per pixel of dy) between top and bottom halves of the ROI
	// so rows align cleanly when compositing across partially blurred regions!
	float bestSlope = 0.0f;
	{
		const int yTop = yBeg + (yEnd - yBeg) / 4;
		const int yBot = yEnd - (yEnd - yBeg) / 4;
		const int dySpan = std::max(1, yBot - yTop);
		const uint8_t* rTop = src.data(0, yTop);
		const uint8_t* rBot = src.data(0, yBot);
		int64_t bestDiff = INT64_MAX;
		int bestShift = 0;
		const int maxShift = std::min(8, w / 16);
		for (int s = -maxShift; s <= maxShift; ++s) {
			int64_t diffSum = 0;
			int cnt = 0;
			for (int x = w / 8 + maxShift; x < w - w / 8 - maxShift; x += 2) {
				diffSum += std::abs(int(rTop[x]) - int(rBot[x + s]));
				++cnt;
			}
			if (cnt > 0 && diffSum < bestDiff) {
				bestDiff = diffSum;
				bestShift = s;
			}
		}
		bestSlope = float(bestShift) / float(dySpan);
	}

	// Build 3 DISJOINT vertical bands (top/mid/bottom thirds) so minLineCount >= 2 genuinely
	// requires independent physical regions of the barcode to agree (never clone a single row!).
	constexpr int N_BANDS = 3;
	const int bandSpan = yEnd - yBeg;
	if (bandSpan < 6)
		return {};

	Image strip(w, N_BANDS, ImageFormat::Lum);
	auto* dst = const_cast<uint8_t*>(strip.data());
	std::vector<uint8_t> compRow(w, 240);

	for (int b = 0; b < N_BANDS; ++b) {
		const int by0 = yBeg + (b * bandSpan) / N_BANDS;
		const int by1 = yBeg + ((b + 1) * bandSpan) / N_BANDS;
		if (by1 <= by0)
			return {};

		for (int x = 0; x < w; ++x) {
			float maxW = 0.0f;
			for (int y = by0; y < by1; ++y) {
				const int sx = std::clamp(static_cast<int>(std::lround(x + (y - yMid) * bestSlope)), 0, w - 1);
				maxW = std::max(maxW, smoothSharp[static_cast<size_t>(y) * w + sx]);
			}

			if (maxW < 80.0f) {
				int sum = 0;
				for (int y = by0; y < by1; ++y) {
					const int sx = std::clamp(static_cast<int>(std::lround(x + (y - yMid) * bestSlope)), 0, w - 1);
					sum += *src.data(sx, y);
				}
				compRow[x] = static_cast<uint8_t>(sum / (by1 - by0));
				continue;
			}

			const float threshW = maxW * 0.55f;
			float wSum = 0.0f, vSum = 0.0f;
			for (int y = by0; y < by1; ++y) {
				const int sx = std::clamp(static_cast<int>(std::lround(x + (y - yMid) * bestSlope)), 0, w - 1);
				float wt = smoothSharp[static_cast<size_t>(y) * w + sx];
				if (wt >= threshW) {
					wt = wt * wt;
					wSum += wt;
					vSum += wt * (*src.data(sx, y));
				}
			}
			compRow[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(vSum / (wSum + 1e-5f) + 0.5f), 0, 255));
		}

		if (deconvolve1D && w > 8) {
			// 5-tap 1D unsharp/deblur kernel on each independent band
			std::vector<uint8_t> deblurred = compRow;
			for (int x = 2; x < w - 2; ++x) {
				float v = 3.2f * compRow[x] - 0.65f * (compRow[x - 1] + compRow[x + 1]) - 0.45f * (compRow[x - 2] + compRow[x + 2]);
				deblurred[x] = static_cast<uint8_t>(std::clamp(static_cast<int>(v + 0.5f), 0, 255));
			}
			compRow = std::move(deblurred);
		}

		std::copy_n(compRow.data(), w, dst + b * w);
	}

	return strip;
}

// Fast coarse-to-fine projection-gradient angle refinement on a deskewed anisotropic/PDF417 crop.
// Locks onto vertical 1D bars and PDF417 start/stop/codeword bars to < 0.3 deg (costs ~0.2 ms, only on failed Pass-1 ROIs).
static float EstimateResidualSkewRad(const ImageView& crop)
{
	const int w = crop.width();
	const int h = crop.height();
	if (w < 48 || h < 20)
		return 0.0f;

	// Use central vertical band (avoid outer quiet-zone padding & human-readable text below 1D)
	const int yBeg = h / 4;
	const int yEnd = std::max(yBeg + 6, h - h / 4);
	const int bandH = yEnd - yBeg;
	const int yStep = std::max(1, bandH / 28);
	const int yMid = (yBeg + yEnd) / 2;

	// Limit column sampling stride for huge crops so this always runs in < 0.2 ms
	const int xStep = (w > 700) ? 2 : 1;
	const int maxShift = std::min(w / 8, static_cast<int>(std::ceil(bandH * 0.5f * 0.19f)) + 2);
	const int x0 = maxShift + 2;
	const int x1 = w - maxShift - 2;
	if (x1 - x0 < 24)
		return 0.0f;
	const int nCols = (x1 - x0) / xStep;

	ZX_THREAD_LOCAL std::vector<int> colSum;
	colSum.resize(nCols);

	auto evalAngleDeg = [&](float deg) -> double {
		const float slope = std::tan(deg * (float(std::numbers::pi) / 180.0f));
		std::fill(colSum.begin(), colSum.end(), 0);
		for (int y = yBeg; y < yEnd; y += yStep) {
			const uint8_t* row = crop.data(0, y);
			const int shift = static_cast<int>(std::lround((y - yMid) * slope));
			const int base = x0 + shift;
			if (xStep == 1) {
				for (int i = 0; i < nCols; ++i)
					colSum[i] += row[base + i];
			} else {
				for (int i = 0; i < nCols; ++i)
					colSum[i] += row[base + i * 2];
			}
		}
		double energy = 0.0;
		for (int i = 0; i + 1 < nCols; ++i) {
			double d = double(colSum[i + 1] - colSum[i]);
			energy += d * d;
		}
		return energy;
	};

	const double zeroScore = evalAngleDeg(0.0f);
	float bestDeg = 0.0f;
	double bestScore = zeroScore;

	// Coarse sweep [-10, +10] deg in 1.25 deg steps
	for (int k = -8; k <= 8; ++k) {
		if (k == 0)
			continue;
		const float deg = k * 1.25f;
		const double sc = evalAngleDeg(deg);
		if (sc > bestScore) {
			bestScore = sc;
			bestDeg = deg;
		}
	}

	// Fine sweep around bestDeg in 0.25 deg steps
	const float centerDeg = bestDeg;
	for (int k = -4; k <= 4; ++k) {
		if (k == 0)
			continue;
		const float deg = centerDeg + k * 0.25f;
		const double sc = evalAngleDeg(deg);
		if (sc > bestScore) {
			bestScore = sc;
			bestDeg = deg;
		}
	}

	// Only re-warp if the angle correction is meaningful and clearly sharpens vertical bars
	if (std::abs(bestDeg) < 0.4f || bestScore < zeroScore * 1.05)
		return 0.0f;
	return -bestDeg * (float(std::numbers::pi) / 180.0f);
}

// Fast check on deskewed anisotropic ROI:
// 1. Real 1D/PDF417 barcodes have a contiguous vertical band of strong horizontal gradient
//    (tolerates generous vertical quiet-zone padding at 45/135 deg while rejecting multi-line text!)
// 2. Inside that active band, horizontal gradient dominates vertical gradient (gx/gy > 1.6 for 1D, > 1.15 for dense stacked PDF417)
static bool PassesAnisotropicBarcodeCheck(const ImageView& crop, bool isStacked)
{
	const int w = crop.width();
	const int h = crop.height();
	if (w < 32 || h < 16)
		return false;
	const int x0 = w / 6, x1 = w - w / 6;
	const int y0 = h / 6, y1 = h - h / 6;
	const int spanX = std::max(1, (x1 - x0) / 2);

	uint8_t minV = 255, maxV = 0;
	for (int y = y0; y < y1; y += 6) {
		const uint8_t* rc = crop.data(0, y);
		for (int x = x0; x < x1; x += 6) {
			if (rc[x] < minV) minV = rc[x];
			if (rc[x] > maxV) maxV = rc[x];
		}
	}
	const int rowGxPerPx = std::clamp(int(maxV - minV) / 52, 2, 4);

	int64_t activeGx = 0, activeGy = 0;
	int checkedRows = 0;
	int curStreak = 0, bestStreak = 0, gap = 0;
	for (int y = y0; y < y1; y += 2) {
		const uint8_t* rm = crop.data(0, std::max(0, y - 1));
		const uint8_t* rc = crop.data(0, y);
		const uint8_t* rp = crop.data(0, std::min(h - 1, y + 1));
		int64_t rowGx = 0, rowGy = 0;
		for (int x = x0; x < x1; x += 2) {
			rowGx += std::abs(int(rc[x + 1]) - int(rc[x - 1]));
			rowGy += std::abs(int(rp[x]) - int(rm[x]));
		}
		++checkedRows;
		if (rowGx > int64_t(spanX) * rowGxPerPx) {
			activeGx += rowGx;
			activeGy += rowGy;
			curStreak = (gap <= 1) ? (curStreak + 1) : 1;
			gap = 0;
			if (curStreak > bestStreak)
				bestStreak = curStreak;
		} else {
			++gap;
			if (gap > 1)
				curStreak = 0;
		}
	}
	if (checkedRows == 0 || bestStreak < 5)
		return false;
	const int minRatio = isStacked ? 11 : 17; // 1.1x for dense 2-mod-height PDF417, 1.7x for 1D
	return activeGx * 10 > activeGy * minRatio;
}

// Column-wise vertical wave dewarp using top/bottom barcode contour envelope (for wrinkled 1D & PDF417 ROIs)
static Image DewarpVerticalWaveROI(const ImageView& src)
{
	const int w = src.width();
	const int h = src.height();
	if (w < 64 || h < 28)
		return {};

	// Measure per-column top & bottom dark-ink envelope (robust against internal barcode content density)
	std::vector<float> midY(w, h * 0.5f);
	std::vector<uint8_t> valid(w, 0);

	// Estimate adaptive dark threshold inside ROI from central percentiles
	int sumVal = 0;
	for (int y = h / 4; y < 3 * h / 4; y += 2) {
		const uint8_t* r = src.data(0, y);
		for (int x = w / 6; x < 5 * w / 6; x += 2)
			sumVal += r[x];
	}
	const int sampleCnt = std::max(1, ((3 * h / 4 - h / 4 + 1) / 2) * ((5 * w / 6 - w / 6 + 1) / 2));
	const int darkThr = std::clamp(sumVal / sampleCnt - 25, 40, 180);

	double sumMid = 0;
	int validCnt = 0;
	for (int x = 2; x < w - 2; ++x) {
		int topY = -1, botY = -1;
		for (int y = 2; y < h - 2; ++y) {
			if (*src.data(x, y) < darkThr) {
				topY = y;
				break;
			}
		}
		if (topY < 0)
			continue;
		for (int y = h - 3; y >= topY; --y) {
			if (*src.data(x, y) < darkThr) {
				botY = y;
				break;
			}
		}
		if (botY - topY >= h / 5) {
			midY[x] = 0.5f * (topY + botY);
			valid[x] = 1;
			sumMid += midY[x];
			++validCnt;
		}
	}
	if (validCnt < w / 4)
		return {};
	const float meanY = static_cast<float>(sumMid / validCnt);

	// Median/mean smooth the midline curve horizontally to follow smooth paper waves without jitter
	const int smoothR = std::clamp(w / 24, 6, 22);
	std::vector<float> shiftY(w, 0.0f);
	float maxAbsShift = 0.0f;

	for (int x = 0; x < w; ++x) {
		float sy = 0;
		int cnt = 0;
		const int x0 = std::max(0, x - smoothR);
		const int x1 = std::min(w - 1, x + smoothR);
		for (int k = x0; k <= x1; ++k) {
			if (valid[k]) {
				sy += midY[k];
				++cnt;
			}
		}
		const float cy = cnt > 0 ? (sy / cnt) : meanY;
		shiftY[x] = cy - meanY;
		maxAbsShift = std::max(maxAbsShift, std::abs(shiftY[x]));
	}

	if (maxAbsShift < 1.8f)
		return {};

	Image dst(w, h, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());
	for (int y = 0; y < h; ++y) {
		for (int x = 0; x < w; ++x) {
			float sy = float(y) + shiftY[x];
			out[y * w + x] = SampleBilinear(src, float(x), sy, 240);
		}
	}
	return dst;
}

static Image Upscale2xROI(const ImageView& src)
{
	const int w = src.width();
	const int h = src.height();
	Image dst(w * 2, h * 2, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());
	for (int y = 0; y < h * 2; ++y) {
		const float fy = (y + 0.5f) * 0.5f - 0.5f;
		for (int x = 0; x < w * 2; ++x) {
			const float fx = (x + 0.5f) * 0.5f - 0.5f;
			out[y * (w * 2) + x] = SampleBilinear(src, std::clamp(fx, 0.0f, float(w - 1)), std::clamp(fy, 0.0f, float(h - 1)));
		}
	}
	return dst;
}

static Image Downscale2xROI(const ImageView& src)
{
	const int dw = src.width() / 2;
	const int dh = src.height() / 2;
	if (dw < 16 || dh < 16)
		return {};
	Image dst(dw, dh, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());
	for (int y = 0; y < dh; ++y) {
		const uint8_t* r0 = src.data(0, y * 2);
		const uint8_t* r1 = src.data(0, y * 2 + 1);
		uint8_t* o = out + y * dw;
		for (int x = 0; x < dw; ++x)
			o[x] = static_cast<uint8_t>((int(r0[2 * x]) + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2);
	}
	return dst;
}

static Image InvertGrayROI(const ImageView& src)
{
	const int w = src.width();
	const int h = src.height();
	Image dst(w, h, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());
	for (int y = 0; y < h; ++y) {
		const uint8_t* r = src.data(0, y);
		uint8_t* o = out + y * w;
		for (int x = 0; x < w; ++x)
			o[x] = static_cast<uint8_t>(255 - r[x]);
	}
	return dst;
}

// Zero-erosion isolated salt-and-pepper despeckle filter for 1-bit scanned PDFs:
// replaces a pixel ONLY when all 4 cardinal neighbors strongly agree against it (never erodes real 1-2px bars!).
static Image DespeckleROI(const ImageView& src, int& fixedCount)
{
	const int w = src.width();
	const int h = src.height();
	fixedCount = 0;
	if (w < 5 || h < 5)
		return {};
	Image dst(w, h, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());
	std::copy_n(src.data(0, 0), w, out);
	std::copy_n(src.data(0, h - 1), w, out + (h - 1) * w);
	for (int y = 1; y < h - 1; ++y) {
		const uint8_t* rm = src.data(0, y - 1);
		const uint8_t* rc = src.data(0, y);
		const uint8_t* rp = src.data(0, y + 1);
		uint8_t* o = out + y * w;
		o[0] = rc[0];
		o[w - 1] = rc[w - 1];
		for (int x = 1; x < w - 1; ++x) {
			const int c = rc[x];
			const int n = rm[x], s = rp[x], l = rc[x - 1], r = rc[x + 1];
			const int minN = std::min({n, s, l, r});
			const int maxN = std::max({n, s, l, r});
			if (c < minN - 90 || c > maxN + 90) {
				o[x] = static_cast<uint8_t>((n + s + l + r + 2) >> 2);
				++fixedCount;
			} else {
				o[x] = static_cast<uint8_t>(c);
			}
		}
	}
	return dst;
}

// Detect dark-background (inverted) sticker inside an ROI even when outer ROI padding touches a bright white page
static bool IsLikelyInvertedSticker(const ImageView& crop, uint8_t outerBorderLum)
{
	if (outerBorderLum < 120)
		return true;
	const int w = crop.width();
	const int h = crop.height();
	if (w < 24 || h < 24)
		return false;
	// Check the left/right/top/bottom quiet-zone bands inside the ROI (10%..20% from edges)
	// AND the overall dark pixel ratio inside the inner 80% of the crop.
	int dark = 0, total = 0;
	const int x0 = w / 10, x1 = w - w / 10;
	const int y0 = h / 10, y1 = h - h / 10;
	for (int y = y0; y < y1; y += 2) {
		const uint8_t* r = crop.data(0, y);
		for (int x = x0; x < x1; x += 2) {
			if (r[x] < 110)
				++dark;
			++total;
		}
	}
	return total > 0 && dark * 100 > total * 48;
}

#ifdef ZXING_ENABLE_1D
// Zero-threshold continuous PSF matched-filter Code 128 decoder for low-DPI / broken-thin-bar ROIs (~1.2-2.0 px/module).
// Splits the active barcode rows into DISJOINT vertical bands and requires >= max(2, minLineCount) independent bands
// to decode the EXACT SAME raw codeword sequence with strict mod-103 checksum and high correlation.
struct Code128PSFTemplates
{
	std::array<std::array<float, 22>, 106> sym{};
	std::array<float, 26> stop{};

	Code128PSFTemplates()
	{
		for (int i = 0; i < 106; ++i) {
			float bits[24];
			bits[0] = 1.0f;  // previous char ends with white space
			bits[23] = -1.0f; // next char starts with black bar
			int pos = 1;
			const auto& pat = OneD::Code128::CODE_PATTERNS[i];
			for (int j = 0; j < 6; ++j) {
				const float v = (j % 2 == 0) ? -1.0f : 1.0f;
				for (int k = 0; k < pat[j] * 2; ++k)
					bits[pos++] = v;
			}
			float mean = 0.0f;
			for (int k = 0; k < 22; ++k) {
				sym[i][k] = 0.25f * bits[k] + 0.50f * bits[k + 1] + 0.25f * bits[k + 2];
				mean += sym[i][k];
			}
			mean /= 22.0f;
			float norm = 0.0f;
			for (int k = 0; k < 22; ++k) {
				sym[i][k] -= mean;
				norm += sym[i][k] * sym[i][k];
			}
			const float invN = 1.0f / std::sqrt(norm + 1e-9f);
			for (int k = 0; k < 22; ++k)
				sym[i][k] *= invN;
		}
		constexpr int stopPat[7] = {2, 3, 3, 1, 1, 1, 2};
		float sbits[28];
		sbits[0] = 1.0f;
		sbits[27] = 1.0f;
		int pos = 1;
		for (int j = 0; j < 7; ++j) {
			const float v = (j % 2 == 0) ? -1.0f : 1.0f;
			for (int k = 0; k < stopPat[j] * 2; ++k)
				sbits[pos++] = v;
		}
		float mean = 0.0f;
		for (int k = 0; k < 26; ++k) {
			stop[k] = 0.25f * sbits[k] + 0.50f * sbits[k + 1] + 0.25f * sbits[k + 2];
			mean += stop[k];
		}
		mean /= 26.0f;
		float norm = 0.0f;
		for (int k = 0; k < 26; ++k) {
			stop[k] -= mean;
			norm += stop[k] * stop[k];
		}
		const float invN = 1.0f / std::sqrt(norm + 1e-9f);
		for (int k = 0; k < 26; ++k)
			stop[k] *= invN;
	}
};

static bool DecodeCode128RawCodesToText(const std::vector<int>& codes, std::string& outTxt, SymbologyIdentifier& outSymId)
{
	if (codes.size() < 3)
		return false;
	const int startCode = codes[0];
	if (startCode < 103 || startCode > 105)
		return false;

	int codeSet = 204 - startCode; // 101=A, 100=B, 99=C
	outSymId = {'C', '0'};
	bool havePosFNC1 = false;
	bool fnc4All = false, fnc4Next = false, shift = false;
	outTxt.clear();
	outTxt.reserve(codes.size() * 2);

	auto emitFnc1 = [&](bool isC) {
		if (!havePosFNC1 && outTxt.empty()) {
			outSymId.modifier = '1';
			outSymId.aiFlag = AIFlag::GS1;
			havePosFNC1 = true;
		} else if (!havePosFNC1 && ((isC && outTxt.size() == 2 && IsDigit(outTxt[0]) && IsDigit(outTxt[1])) ||
									(!isC && outTxt.size() == 1 && IsAlpha(outTxt[0])))) {
			outSymId.modifier = '2';
			outSymId.aiFlag = AIFlag::AIM;
			havePosFNC1 = true;
		} else {
			outTxt.push_back(char(29));
		}
	};

	for (size_t i = 1; i + 1 < codes.size(); ++i) {
		const int code = codes[i];
		if (code < 0 || code >= 103)
			return false;
		const bool shifted = shift;
		const int baseCS = codeSet;
		const int curCS = shifted ? (baseCS == 101 ? 100 : 101) : baseCS;
		if (baseCS == 99) {
			if (code < 100) {
				outTxt.push_back(char('0' + code / 10));
				outTxt.push_back(char('0' + code % 10));
			} else if (code == 102) {
				emitFnc1(true);
			} else {
				codeSet = code;
			}
		} else {
			if (shifted)
				shift = false;
			if (code == 102) {
				emitFnc1(false);
			} else if (code == 97 || code == 96) {
				// FNC2 / FNC3
			} else if (code == 98) {
				if (shifted)
					return false;
				shift = true;
			} else if (code == 101 || code == 100) {
				if (curCS == code) {
					if (fnc4Next)
						fnc4All = !fnc4All;
					fnc4Next = !fnc4Next;
				} else {
					codeSet = code;
				}
			} else if (code == 99) {
				codeSet = 99;
			} else {
				int offset = (curCS == 101 && code >= 64) ? (fnc4All == fnc4Next ? -64 : 64)
														  : (fnc4All == fnc4Next ? ' ' : ' ' + 128);
				outTxt.push_back(char(code + offset));
				fnc4Next = false;
			}
		}
	}
	return !outTxt.empty();
}

struct BandDecodeResult
{
	std::vector<int> codes;
	float xL = 0, xR = 0;
	float avgCorr = 0;
	bool reversed = false;
};

static bool DecodeCode128BandOneDir(const float* col, int w, const Code128PSFTemplates& tpl, BandDecodeResult& out)
{
	if (w < 48)
		return false;

	// Isolate the contiguous high-gradient horizontal barcode span (robust to nearby borders/lines)
	ZX_THREAD_LOCAL std::vector<float> grad, smGrad;
	grad.resize(w);
	grad[0] = grad[w - 1] = 0.0f;
	for (int x = 1; x < w - 1; ++x)
		grad[x] = std::abs(col[x + 1] - col[x - 1]);

	const int R = std::clamp(w / 28, 6, 14);
	smGrad.resize(w);
	float acc = 0.0f;
	for (int x = 0; x <= std::min(w - 1, R); ++x)
		acc += grad[x];
	float maxG = 0.0f;
	for (int x = 0; x < w; ++x) {
		smGrad[x] = acc;
		if (acc > maxG)
			maxG = acc;
		if (x + R + 1 < w)
			acc += grad[x + R + 1];
		if (x - R >= 0)
			acc -= grad[x - R];
	}
	if (maxG < 10.0f)
		return false;

	const float gThr = maxG * 0.16f;
	int bestL = 0, bestR = 0, curL = -1;
	for (int x = 0; x < w; ++x) {
		if (smGrad[x] >= gThr) {
			if (curL < 0)
				curL = x;
			if (x - curL > bestR - bestL) {
				bestL = curL;
				bestR = x;
			}
		} else {
			curL = -1;
		}
	}
	if (bestR - bestL < 36)
		return false;

	const int sL = std::max(0, bestL - 4);
	const int sR = std::min(w - 1, bestR + 4);
	float lo = 255.0f, hi = 0.0f;
	for (int x = sL; x <= sR; ++x) {
		lo = std::min(lo, col[x]);
		hi = std::max(hi, col[x]);
	}
	if (hi - lo < 40.0f)
		return false;

	const float thr = lo + 0.72f * (hi - lo);
	int iL = -1, iR = -1;
	for (int x = sL; x <= sR; ++x) {
		if (col[x] < thr) {
			iL = x;
			break;
		}
	}
	for (int x = sR; x >= sL; --x) {
		if (col[x] < thr) {
			iR = x;
			break;
		}
	}
	if (iL < 0 || iR - iL < 36)
		return false;

	const float xL0 = (iL > 0 && col[iL - 1] > col[iL]) ? (iL - 1 + (col[iL - 1] - thr) / (col[iL - 1] - col[iL])) : float(iL);
	const float xR0 = (iR + 1 < w && col[iR + 1] > col[iR]) ? (iR + (thr - col[iR]) / (col[iR + 1] - col[iR])) : float(iR);
	const float span = xR0 - xL0;
	if (span < 40.0f)
		return false;

	auto sampleAt = [&](float fx) -> float {
		fx = std::clamp(fx, 0.0f, float(w - 1));
		int ix = std::min(static_cast<int>(fx), w - 2);
		float t = fx - ix;
		return col[ix] + t * (col[ix + 1] - col[ix]);
	};

	auto sample22 = [&](float startX, float m, float v[22]) -> float {
		float mean = 0.0f;
		for (int k = 0; k < 22; ++k) {
			v[k] = sampleAt(startX + (k * 0.5f + 0.25f) * m);
			mean += v[k];
		}
		mean /= 22.0f;
		float norm = 0.0f;
		for (int k = 0; k < 22; ++k) {
			v[k] -= mean;
			norm += v[k] * v[k];
		}
		return std::sqrt(norm);
	};

	auto bestStart = [&](const float v[22], float vn, int& codeOut) -> float {
		if (vn < 1e-3f)
			return -1.0f;
		float best = -2.0f;
		int bc = 103;
		for (int c = 103; c <= 105; ++c) {
			float d = 0.0f;
			for (int k = 0; k < 22; ++k)
				d += tpl.sym[c][k] * v[k];
			if (d > best) {
				best = d;
				bc = c;
			}
		}
		codeOut = bc;
		return best / vn;
	};

	auto bestData = [&](const float v[22], float vn, int& codeOut) -> float {
		if (vn < 1e-3f)
			return -1.0f;
		float best = -2.0f;
		int bc = 0;
		for (int c = 0; c < 103; ++c) {
			float d = 0.0f;
			const auto& t = tpl.sym[c];
			for (int k = 0; k < 22; ++k)
				d += t[k] * v[k];
			if (d > best) {
				best = d;
				bc = c;
			}
		}
		codeOut = bc;
		return best / vn;
	};

	auto stopCorr = [&](float startX, float m) -> float {
		float v[26];
		float mean = 0.0f;
		for (int k = 0; k < 26; ++k) {
			v[k] = sampleAt(startX + (k * 0.5f + 0.25f) * m);
			mean += v[k];
		}
		mean /= 26.0f;
		float norm = 0.0f, d = 0.0f;
		for (int k = 0; k < 26; ++k) {
			v[k] -= mean;
			norm += v[k] * v[k];
			d += tpl.stop[k] * v[k];
		}
		return (norm > 1e-6f) ? (d / std::sqrt(norm)) : -1.0f;
	};

	float bestAvgCorr = 0.0f;
	bool foundAny = false;
	std::vector<int> codes;

	for (int N = 4; N <= 36; ++N) {
		const float mods = float(11 * N + 13);
		const float m0 = span / mods;
		if (m0 < 0.95f || m0 > 8.0f)
			continue;

		// Fast start + stop pre-gate at initial outer edges
		float v22[22];
		int scCode = 104;
		float vn = sample22(xL0, m0, v22);
		float sc0 = bestStart(v22, vn, scCode);
		if (sc0 < 0.62f)
			continue;
		float ec0 = stopCorr(xL0 + 11 * N * m0, m0);
		if (ec0 < 0.62f)
			continue;

		// Verify quiet zones on left & right of barcode
		const int qL0 = std::max(0, static_cast<int>(std::floor(xL0 - 3.5f * m0)));
		const int qL1 = std::max(qL0 + 1, static_cast<int>(std::floor(xL0 - 0.5f * m0)));
		const int qR0 = std::min(w - 1, static_cast<int>(std::ceil(xR0 + 0.5f * m0)));
		const int qR1 = std::min(w, static_cast<int>(std::ceil(xR0 + 3.5f * m0)));
		if (qL1 > qL0 && qR1 > qR0) {
			float mL = 0.0f, mR = 0.0f;
			for (int x = qL0; x < qL1; ++x)
				mL += col[x];
			for (int x = qR0; x < qR1; ++x)
				mR += col[x];
			mL /= (qL1 - qL0);
			mR /= (qR1 - qR0);
			if (mL < lo + 0.55f * (hi - lo) || mR < lo + 0.55f * (hi - lo))
				continue;
		}

		// Coarse 7x7 rigid global grid refinement in module units (DPI-invariant across 150..400 dpi!)
		float bestCoarse = -1.0f;
		float bestXL = xL0, bestXR = xR0;
		const int kStep = std::max(1, (N - 1) / 4);
		const float cStep = 0.26f * m0;
		const float fStep = 0.09f * m0;
		for (int iDL = -3; iDL <= 3; ++iDL) {
			const float xl = xL0 + iDL * cStep;
			for (int iDR = -3; iDR <= 3; ++iDR) {
				const float xr = xR0 + iDR * cStep;
				const float mm = (xr - xl) / mods;
				int dummy = 0;
				float tot = bestStart(v22, sample22(xl, mm, v22), dummy) + stopCorr(xl + 11 * N * mm, mm);
				if (tot < 1.25f)
					continue;
				for (int k = 1; k < N; k += kStep)
					tot += bestData(v22, sample22(xl + 11 * k * mm, mm, v22), dummy);
				if (tot > bestCoarse) {
					bestCoarse = tot;
					bestXL = xl;
					bestXR = xr;
				}
			}
		}

		// Fine 5x5 rigid global grid refinement evaluating ALL N symbols + exact mod-103 checksum
		codes.resize(N);
		for (int iDL = -2; iDL <= 2; ++iDL) {
			const float xl = bestXL + iDL * fStep;
			for (int iDR = -2; iDR <= 2; ++iDR) {
				const float xr = bestXR + iDR * fStep;
				const float mm = (xr - xl) / mods;
				float sc = bestStart(v22, sample22(xl, mm, v22), codes[0]);
				if (sc < 0.78f)
					continue;
				float ec = stopCorr(xl + 11 * N * mm, mm);
				if (ec < 0.78f)
					continue;
				float minC = std::min(sc, ec);
				float sumC = sc + ec;
				bool ok = true;
				for (int k = 1; k < N; ++k) {
					float c = bestData(v22, sample22(xl + 11 * k * mm, mm, v22), codes[k]);
					if (c < 0.74f) {
						ok = false;
						break;
					}
					minC = std::min(minC, c);
					sumC += c;
				}
				if (!ok)
					continue;
				const float avgC = sumC / float(N + 1);
				if (avgC < 0.84f || avgC <= bestAvgCorr)
					continue;
				int chk = codes[0];
				for (int k = 1; k + 1 < N; ++k)
					chk += k * codes[k];
				if ((chk % 103) == codes[N - 1]) {
					bestAvgCorr = avgC;
					out.codes = codes;
					out.xL = xl;
					out.xR = xr;
					out.avgCorr = avgC;
					foundAny = true;
				}
			}
		}
	}
	return foundAny;
}

static Barcodes DecodeCode128MatchedFilterROI(const ImageView& src, int minLineCount)
{
	const int w = src.width(), h = src.height();
	if (w < 48 || h < 12)
		return {};

	// 1. Find the active barcode vertical row range (excludes human-readable text underneath!)
	std::vector<float> rowG(h, 0.0f);
	float maxRowG = 0.0f;
	for (int y = 0; y < h; ++y) {
		const uint8_t* r = src.data(0, y);
		int64_t g = 0;
		for (int x = 1; x < w - 1; ++x)
			g += std::abs(int(r[x + 1]) - int(r[x - 1]));
		rowG[y] = float(g) / float(w);
		if (rowG[y] > maxRowG)
			maxRowG = rowG[y];
	}
	if (maxRowG < 6.0f)
		return {};

	const float thr = maxRowG * 0.55f;
	int bestS = 0, bestE = 0, curS = -1;
	for (int y = 0; y < h; ++y) {
		if (rowG[y] >= thr) {
			if (curS < 0)
				curS = y;
			if (y - curS + 1 > bestE - bestS) {
				bestS = curS;
				bestE = y + 1;
			}
		} else {
			curS = -1;
		}
	}
	int bandH = bestE - bestS;
	if (bandH < 8)
		return {};
	const int trim = std::min(2, bandH / 8);
	const int y0 = bestS + trim;
	const int y1 = bestE - trim;
	bandH = y1 - y0;
	if (bandH < 6)
		return {};
	const int yMid = (y0 + y1) / 2;

	// 2. Fine sub-pixel skew alignment across [y0..y1]
	float bestSlope = 0.0f;
	{
		ZX_THREAD_LOCAL std::vector<float> prof;
		prof.resize(w);
		double bestE2 = -1.0;
		for (int k = -10; k <= 10; ++k) {
			const float sl = k * 0.005f;
			std::fill(prof.begin(), prof.end(), 0.0f);
			for (int y = y0; y < y1; y += 2) {
				const uint8_t* r = src.data(0, y);
				const float sh = (y - yMid) * sl;
				for (int x = 2; x < w - 2; ++x) {
					float fx = std::clamp(x + sh, 0.0f, float(w - 1));
					int ix = std::min(static_cast<int>(fx), w - 2);
					float t = fx - ix;
					prof[x] += r[ix] + t * (r[ix + 1] - r[ix]);
				}
			}
			double e = 0.0;
			for (int x = 2; x < w - 3; ++x) {
				double d = double(prof[x + 1] - prof[x]);
				e += d * d;
			}
			if (e > bestE2) {
				bestE2 = e;
				bestSlope = sl;
			}
		}
	}

	// 3. Build DISJOINT vertical bands (2 disjoint halves first for max SNR; fall back to 3 disjoint thirds if tall & damaged)
	static const Code128PSFTemplates tpl;
	const int reqMatches = std::max(2, minLineCount);

	auto tryDisjointBands = [&](int nBands, int& hitCountOut) -> Barcodes {
		hitCountOut = 0;
		if (nBands < reqMatches)
			return {};
		std::vector<float> col(w), revCol(w);
		std::vector<BandDecodeResult> hits;
		hits.reserve(nBands);
		for (int b = 0; b < nBands; ++b) {
			const int by0 = y0 + (b * bandH) / nBands;
			const int by1 = y0 + ((b + 1) * bandH) / nBands;
			const int cnt = std::max(1, by1 - by0);
			for (int x = 0; x < w; ++x) {
				float sum = 0.0f;
				for (int y = by0; y < by1; ++y) {
					const uint8_t* r = src.data(0, y);
					float fx = std::clamp(x + (y - yMid) * bestSlope, 0.0f, float(w - 1));
					int ix = std::min(static_cast<int>(fx), w - 2);
					float t = fx - ix;
					sum += r[ix] + t * (r[ix + 1] - r[ix]);
				}
				col[x] = sum / float(cnt);
			}
			BandDecodeResult br;
			if (DecodeCode128BandOneDir(col.data(), w, tpl, br)) {
				br.reversed = false;
				hits.push_back(std::move(br));
			} else {
				for (int x = 0; x < w; ++x)
					revCol[x] = col[w - 1 - x];
				if (DecodeCode128BandOneDir(revCol.data(), w, tpl, br)) {
					br.reversed = true;
					float origXL = float(w - 1) - br.xR;
					float origXR = float(w - 1) - br.xL;
					br.xL = origXL;
					br.xR = origXR;
					hits.push_back(std::move(br));
				}
			}
		}
		hitCountOut = Size(hits);
		for (size_t i = 0; i < hits.size(); ++i) {
			int matches = 1;
			for (size_t j = i + 1; j < hits.size(); ++j) {
				if (hits[j].reversed == hits[i].reversed && hits[j].codes == hits[i].codes)
					++matches;
			}
			if (matches >= reqMatches) {
				std::string txt;
				SymbologyIdentifier symId;
				if (!DecodeCode128RawCodesToText(hits[i].codes, txt, symId))
					continue;
				int xStart = std::clamp(static_cast<int>(std::lround(hits[i].xL)), 0, w - 1);
				int xStop = std::clamp(static_cast<int>(std::lround(hits[i].xR)), 0, w - 1);
				if (hits[i].reversed)
					std::swap(xStart, xStop);
				BarcodeData bd = LinearBarcode(BarcodeFormat::Code128, txt, yMid, xStart, xStop, symId);
				bd.lineCount = matches;
				bd.position = {PointI{xStart, y0}, PointI{xStop, y0}, PointI{xStop, y1}, PointI{xStart, y1}};
				if (hits[i].reversed)
					bd.position = {PointI{xStop, y1}, PointI{xStart, y1}, PointI{xStart, y0}, PointI{xStop, y0}};
				Barcodes out;
				out.emplace_back(std::move(bd));
				return out;
			}
		}
		return {};
	};

	int hits2 = 0;
	if (auto res = tryDisjointBands(2, hits2); !res.empty())
		return res;
	if (hits2 >= 1 && bandH >= 15) {
		int hits3 = 0;
		if (auto res = tryDisjointBands(3, hits3); !res.empty())
			return res;
	}
	return {};
}
#endif

} // namespace

Barcodes DetectAndReadDeskewedROIs(const ImageView& lumIv, const ReaderOptions& opts,
								   const MultiFormatReader& /*fullReader*/, const Barcodes& existing,
								   int maxAdditionalSymbols)
{
	if (maxAdditionalSymbols <= 0)
		return {};

	auto rois = FindBarcodeROIs(lumIv);
	if (rois.empty())
		return {};

	using enum BarcodeFormat;
	const BarcodeFormats anisoFormats = AllLinear | PDF417 | CompactPDF417 | MicroPDF417;
	const BarcodeFormats stackedFormats = PDF417 | CompactPDF417 | MicroPDF417;
	const BarcodeFormats isoFormats = QRCode | DataMatrix | Aztec | MaxiCode;

	auto intersectFormats = [&](BarcodeFormats subset) {
		return opts.formats().empty() ? subset : (subset & opts.formats());
	};

	const auto effAnisoFormats = intersectFormats(anisoFormats);
	const auto effLinearFormats = intersectFormats(AllLinear);
	const auto effStackedFormats = intersectFormats(stackedFormats);
	const auto effIsoFormats = intersectFormats(isoFormats);

	ReaderOptions anisoOpts = opts;
	anisoOpts.formats(effAnisoFormats).tryDownscale(false).tryRotate(false).maxNumberOfSymbols(1);
	std::unique_ptr<MultiFormatReader> anisoReader;
	if (!effAnisoFormats.empty())
		anisoReader = std::make_unique<MultiFormatReader>(anisoOpts);

	ReaderOptions anisoFastOpts = anisoOpts;
	anisoFastOpts.tryHarder(false);
	std::unique_ptr<MultiFormatReader> anisoFastReader;
	if (!effAnisoFormats.empty())
		anisoFastReader = std::make_unique<MultiFormatReader>(anisoFastOpts);

	ReaderOptions linearFastOpts = opts;
	linearFastOpts.formats(effLinearFormats).tryDownscale(false).tryRotate(false).tryHarder(false).maxNumberOfSymbols(1);
	std::unique_ptr<MultiFormatReader> linearFastReader;
	if (!effLinearFormats.empty())
		linearFastReader = std::make_unique<MultiFormatReader>(linearFastOpts);

	ReaderOptions stackedOpts = opts;
	stackedOpts.formats(effStackedFormats).tryDownscale(false).tryRotate(false).maxNumberOfSymbols(1);
	std::unique_ptr<MultiFormatReader> stackedReader;
	if (!effStackedFormats.empty())
		stackedReader = std::make_unique<MultiFormatReader>(stackedOpts);

	ReaderOptions isoOpts = opts;
	isoOpts.formats(effIsoFormats).tryDownscale(false).maxNumberOfSymbols(1);
	std::unique_ptr<MultiFormatReader> isoReader;
	if (!effIsoFormats.empty())
		isoReader = std::make_unique<MultiFormatReader>(isoOpts);

	// Fast 2D reader for secondary fallback passes (Pass 2b/4/5): skips redundant maxError=1 + 2-FP QR retries
	ReaderOptions isoFastOpts = opts;
	isoFastOpts.formats(effIsoFormats).tryDownscale(true).maxNumberOfSymbols(1);
	std::unique_ptr<MultiFormatReader> isoFastReader;
	if (!effIsoFormats.empty())
		isoFastReader = std::make_unique<MultiFormatReader>(isoFastOpts);

	Barcodes found;
	int remaining = maxAdditionalSymbols;

	auto acceptResults = [&](Barcodes&& rs, const ROICandidate& roi, int roiW, int roiH, bool inverted, float scaleFromRoi = 1.0f) {
		bool added = false;
		for (auto& r : rs) {
			// Guard against Reed-Solomon miscorrection on warped/sheared PDF417 ROI fallbacks when 100% of EC capacity is exhausted (UEC == 0.00)
			if (r.format() == BarcodeFormat::PDF417) {
				auto uec = r.extra("UEC");
				if (!uec.empty() && std::strtof(uec.c_str(), nullptr) <= 0.001f)
					continue;
			}
			r.d->position = MapPositionToFullImage(r.position(), roi, roiW, roiH, scaleFromRoi);
			if (!IsDuplicateInList(existing, r, roi) && !IsDuplicateInList(found, r, roi)) {
				r.setReaderOptions(opts);
				r.d->isInverted = inverted;
				found.push_back(std::move(r));
				--remaining;
				added = true;
			}
		}
		return added;
	};

	for (const auto& origRoi : rois) {
		if (remaining <= 0)
			break;

		ROICandidate roi = origRoi;
		if (AlreadyCoveredByExisting(roi, existing) || AlreadyCoveredByExisting(roi, found))
			continue;

		const MultiFormatReader* primaryReader =
			roi.isStacked ? stackedReader.get() : (roi.isAnisotropic ? anisoReader.get() : isoReader.get());
		if (!primaryReader)
			continue;

		int roiW = 0, roiH = 0;
		uint8_t borderLum = 240;
		Image crop = WarpROI(lumIv, roi, roiW, roiH, borderLum);

		// Reject text paragraphs & non-barcode clutter before running readers
		if (roi.isAnisotropic && !PassesAnisotropicBarcodeCheck(crop, roi.isStacked))
			continue;

		// For thin 1D ROIs (roiH <= 140), use pure linearFastReader in fallback passes so PDF417 never triggers
		// a full-ROI 2D Sauvola integral image (getBlackMatrix) on thin 1D/text strips!
		const MultiFormatReader* fastAniso =
			roi.isStacked ? nullptr : ((roiH <= 140 && linearFastReader) ? linearFastReader.get() : anisoFastReader.get());

		auto prepareWorkCrop = [&](const Image& srcCrop, Image& invBuf, bool& isInv) -> ImageView {
			const bool likelyInv = opts.tryInvert() && IsLikelyInvertedSticker(srcCrop, borderLum);
			if (likelyInv) {
				invBuf = InvertGrayROI(srcCrop);
				isInv = true;
				return invBuf;
			}
			isInv = false;
			return srcCrop;
		};

		Image invCrop;
		bool cropIsInverted = false;
		ImageView workCrop = prepareWorkCrop(crop, invCrop, cropIsInverted);

		auto tryWorkBitmap = [&](BinaryBitmap& bm, const MultiFormatReader& rdr, float scaleFromRoi = 1.0f) -> bool {
			return acceptResults(rdr.read(bm, 1), roi, roiW, roiH, cropIsInverted, scaleFromRoi);
		};

		// Pass 1: Fast HybridBinarizer on tight deskewed ROI (fast reader first on 1D/PDF417, then full)
		{
			HybridBinarizer bm(workCrop);
			if (roi.isAnisotropic && fastAniso && tryWorkBitmap(bm, *fastAniso))
				continue;
			if (tryWorkBitmap(bm, *primaryReader))
				continue;
			if (!cropIsInverted && opts.tryInvert() && !roi.isAnisotropic) {
				bm.invert();
				if (acceptResults(primaryReader->read(bm, 1), roi, roiW, roiH, true))
					continue;
			}
		}

		// Pass 1b: Fine projection-gradient angle lock (< 0.3 deg) for failed anisotropic / PDF417 ROIs!
		if (roi.isAnisotropic) {
			const float dAngle = EstimateResidualSkewRad(workCrop);
			if (dAngle != 0.0f) {
				roi.angleRad += dAngle;
				crop = WarpROI(lumIv, roi, roiW, roiH, borderLum);
				workCrop = prepareWorkCrop(crop, invCrop, cropIsInverted);
				HybridBinarizer bm(workCrop);
				if (fastAniso && tryWorkBitmap(bm, *fastAniso))
					continue;
				if (tryWorkBitmap(bm, *primaryReader))
					continue;
			}
		}

		// Pass 2: GlobalHistogram + Local adaptive 1D / Sauvola 2D binarizer
		{
			if (roi.isAnisotropic) {
				GlobalHistogramBinarizer gbm(workCrop);
				const MultiFormatReader& gRdr = fastAniso ? *fastAniso : *primaryReader;
				if (tryWorkBitmap(gbm, gRdr))
					continue;
			}
			if (!roi.isStacked) {
				LocalAdaptiveROIBinarizer bm(workCrop, 0.2f, std::clamp(std::min(roiW, roiH) / 6, 8, 18));
				const MultiFormatReader& rdr2 = (roi.isAnisotropic && fastAniso) ? *fastAniso : *primaryReader;
				if (tryWorkBitmap(bm, rdr2))
					continue;
			}
		}

		// Pass 2b: Zero-erosion isolated speckle removal + morphological close for 1-bit scanned PDFs
		if (!roi.isStacked) {
			const MultiFormatReader& rdr2b = (!roi.isAnisotropic && isoFastReader) ? *isoFastReader : *primaryReader;
			int fixedCount = 0;
			if (Image clean = DespeckleROI(workCrop, fixedCount); fixedCount >= 2 && clean.data()) {
				HybridBinarizer bm(clean);
				if (tryWorkBitmap(bm, rdr2b))
					continue;
				if (!roi.isAnisotropic) {
					bm.close();
					if (tryWorkBitmap(bm, rdr2b))
						continue;
				}
			} else if (!roi.isAnisotropic) {
				HybridBinarizer bm(workCrop);
				bm.close();
				if (tryWorkBitmap(bm, rdr2b))
					continue;
			}
		}

		// Pass 3: For anisotropic (1D/PDF417) ROIs, try vertical-wave dewarp & (for 1D) sharpness composite
		if (roi.isAnisotropic && !roi.isStacked) {
			if (Image dewarped = DewarpVerticalWaveROI(workCrop); dewarped.data()) {
				HybridBinarizer bm1(dewarped);
				if (tryWorkBitmap(bm1, *primaryReader))
					continue;
				if (fastAniso) {
					LocalAdaptiveROIBinarizer bm2(dewarped);
					if (tryWorkBitmap(bm2, *fastAniso))
						continue;
				}
			}

			if (fastAniso) {
				if (Image comp = SharpnessComposite1DROI(workCrop); comp.data()) {
					LocalAdaptiveROIBinarizer bm(comp);
					if (tryWorkBitmap(bm, *fastAniso))
						continue;
					HybridBinarizer bm2(comp);
					if (tryWorkBitmap(bm2, *fastAniso))
						continue;
				}
			}
		}

		// Pass 4: Unsharp mask sharpening (defeats soft-focus / blurred 1D and 2D barcodes)
		if (!roi.isStacked) {
			Image sharp = UnsharpMaskROI(workCrop, 2, 2.0f);
			const MultiFormatReader& rdr4 =
				(roi.isAnisotropic && fastAniso) ? *fastAniso : ((!roi.isAnisotropic && isoFastReader) ? *isoFastReader : *primaryReader);
			HybridBinarizer bm1(sharp);
			if (tryWorkBitmap(bm1, rdr4))
				continue;
			if (!roi.isAnisotropic && roiW * roiH <= 90000) {
				LocalAdaptiveROIBinarizer bm2(sharp, 0.15f, std::clamp(std::min(roiW, roiH) / 6, 8, 18));
				if (tryWorkBitmap(bm2, rdr4))
					continue;
			}

			if (roi.isAnisotropic && fastAniso) {
				if (Image comp = SharpnessComposite1DROI(workCrop, true); comp.data()) {
					HybridBinarizer bm3(comp);
					if (tryWorkBitmap(bm3, *fastAniso))
						continue;
					LocalAdaptiveROIBinarizer bm4(comp);
					if (tryWorkBitmap(bm4, *fastAniso))
						continue;
				}
			}
		}

		// Pass 5a: 2x upscale for small/low-DPI ROIs (150-200 dpi KV PDF417, thin 1D, small DataMatrix!)
		if ((roi.isAnisotropic && roiH <= 260 && roiW <= 680 && roiW * roiH <= 150000) ||
			(!roi.isAnisotropic && std::max(roiW, roiH) <= 240)) {
			Image up = Upscale2xROI(workCrop);
			HybridBinarizer bm(up);
			const MultiFormatReader& upRdr = (!roi.isAnisotropic && isoFastReader) ? *isoFastReader : *primaryReader;
			if (tryWorkBitmap(bm, upRdr, 2.0f))
				continue;
			if (roi.isAnisotropic && fastAniso) {
				if (roiH <= 160) {
					GlobalHistogramBinarizer gbm(up);
					if (tryWorkBitmap(gbm, *primaryReader, 2.0f))
						continue;
				}
				LocalAdaptiveROIBinarizer bm2(up);
				if (tryWorkBitmap(bm2, *fastAniso, 2.0f))
					continue;
			}
		}

#ifdef ZXING_ENABLE_1D
		// Pass 5b0: Zero-threshold multi-band PSF matched-filter Code 128 fallback BEFORE 2x downscale!
		// Prevents 2x downscale from blurring narrow bars on upscaled/low-DPI Code 128s.
		if (roi.isAnisotropic && !roi.isStacked && opts.hasAnyFormat(BarcodeFormat::Code128)) {
			if (auto mf = DecodeCode128MatchedFilterROI(workCrop, std::max<int>(2, opts.minLineCount())); !mf.empty()) {
				if (acceptResults(std::move(mf), roi, roiW, roiH, cropIsInverted))
					continue;
			}
		}
#endif

		// Pass 5b: 2x downscale for huge 300/400 DPI ROIs (reduces residual skew drift in PDF417 and noise in 2D/Code39)
		if (std::max(roiW, roiH) > 600) {
			if (Image down = Downscale2xROI(workCrop); down.data()) {
				HybridBinarizer bm(down);
				if (tryWorkBitmap(bm, *primaryReader, 0.5f))
					continue;
			}
		}

		// Pass 5b2: Tightly-gated sheared KV PDF417 fallback (+/- 4 deg horizontal-row alignment when shear tilts bars vs rows).
		// Requires non-zero unused Reed-Solomon capacity (UEC >= 0.20) to prevent RS miscorrection on heavily degraded symbols!
		if (roi.isAnisotropic && !roi.isStacked && stackedReader && roi.coherence >= 0.45f && roiW >= 460 && roiH >= 170) {
			bool solved = false;
			constexpr float kShearDelta = 4.0f * float(std::numbers::pi) / 180.0f;
			for (float delta : {-kShearDelta, kShearDelta}) {
				ROICandidate sRoi = roi;
				sRoi.angleRad = roi.angleRad + delta;
				sRoi.halfU = std::min(sRoi.halfU * 1.15f, float(std::max(lumIv.width(), lumIv.height())) * 0.5f);
				int sw = 0, sh = 0;
				uint8_t sbl = 240;
				Image sCrop = WarpROI(lumIv, sRoi, sw, sh, sbl);
				Image sInv;
				bool sIsInv = false;
				ImageView sWork = prepareWorkCrop(sCrop, sInv, sIsInv);
				HybridBinarizer sbm(sWork);
				auto rs = stackedReader->read(sbm, 1);
				// Require >= 20% unused error correction capacity (rejects UEC=0.00 RS misdecodes on extreme shear!)
				std::erase_if(rs, [](const Barcode& b) {
					auto ex = b.extra("UEC");
					return ex.empty() || std::strtof(ex.c_str(), nullptr) < 0.20f;
				});
				if (!rs.empty() && acceptResults(std::move(rs), sRoi, sw, sh, sIsInv)) {
					solved = true;
					break;
				}
			}
			if (solved)
				continue;
		}
	}

	return found;
}

} // namespace ZXing
