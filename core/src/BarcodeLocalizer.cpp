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
#ifdef ZXING_ENABLE_PDF417
#include "DecoderResult.h"
#include "DetectorResult.h"
#include "ReedSolomon.h"
#include "pdf417/PDFCodewordDecoder.h"
#include "pdf417/PDFDecoder.h"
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
	bool isSmall2DPeak = false;         // compact high-energy 2D checkerboard peak (small low-DPI Data Matrix)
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
static std::vector<ROICandidate> FindBarcodeROIs(const ImageView& iv, const Barcodes& existing)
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
		float darkFrac = 0;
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
			int sumLum = 0;
			uint8_t minV = 255, maxV = 0;

			for (int y = y0; y < y1; y += step) {
				const uint8_t* rm = iv.data(0, y - gradStep);
				const uint8_t* rc = iv.data(0, y);
				const uint8_t* rp = iv.data(0, y + gradStep);
				for (int x = x0; x < x1; x += step) {
					const uint8_t v = rc[x];
					if (v < minV) minV = v;
					if (v > maxV) maxV = v;
					sumLum += v;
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
			cell.darkFrac = float(int(maxV) * totalPx - sumLum) / float(std::max(1, (int(maxV) - int(minV)) * totalPx));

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

				const float padU = isStacked ? std::max(64.0f, widthU * 0.24f)
											 : (widthU <= 84.0f ? std::max(36.0f, widthU * 0.45f) : std::max(28.0f, widthU * 0.18f));
				const float padV = isStacked ? std::max(36.0f, heightV * 0.28f)
											 : (heightV <= 84.0f ? std::max(36.0f, heightV * 0.45f) : std::max(28.0f, heightV * 0.18f));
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
				const float sizeBoost = isStacked ? std::sqrt(float(nCells)) : std::min(std::sqrt(float(nCells)), 5.0f);
				cand.score = static_cast<float>(sumEnergy / nCells) * sizeBoost *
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

	// Pass C: High-energy compact 2D checkerboard peak detector (recovers tiny 150-200 dpi Data Matrix symbols
	// that are only 2-3 cells wide or sit inside noisy backgrounds / adjacent to form lines where Pass B merges or drops them).
	{
		std::vector<float> cellEnergies;
		cellEnergies.reserve(cells.size() / 4);
		for (size_t i = 0; i < cells.size(); i += 4)
			cellEnergies.push_back(cells[i].energy);
		float bgEnergy = 0.0f;
		if (!cellEnergies.empty()) {
			std::nth_element(cellEnergies.begin(), cellEnergies.begin() + cellEnergies.size() / 2, cellEnergies.end());
			bgEnergy = cellEnergies[cellEnergies.size() / 2];
		}
		const float minPeakE = std::max(8500.0f, bgEnergy * 2.8f);

		const float minDark = (maxDim <= 2400) ? 0.30f : 0.36f;
		auto peakScore = [&](const Cell& c) -> float {
			if (c.kind != 2 || c.energy < minPeakE || c.oscillation < 0.80f || c.coherence > 0.46f)
				return 0.0f;
			if (c.darkFrac < minDark || c.darkFrac > 0.70f)
				return 0.0f;
			return c.energy * std::max(0.20f, 1.0f - std::abs(c.darkFrac - 0.50f) * 2.0f);
		};

		struct Peak2D { int cx, cy; float score; };
		std::vector<Peak2D> peaks;
		for (int cy = 1; cy < ch - 1; ++cy) {
			for (int cx = 1; cx < cw - 1; ++cx) {
				const auto& c = cells[static_cast<size_t>(cy) * cw + cx];
				const float sc = peakScore(c);
				if (sc <= 0.0f)
					continue;
				// Require local maximum in 5x5 cell window and compact support (rejects large PDF417s / dense tables)
				bool isMax = true;
				int dense5x5 = 0;
				const float nbrE = minPeakE * 0.45f;
				for (int dy = -2; dy <= 2 && isMax; ++dy) {
					const int ny = cy + dy;
					if (ny < 0 || ny >= ch) continue;
					for (int dx = -2; dx <= 2; ++dx) {
						const int nx = cx + dx;
						if (nx < 0 || nx >= cw) continue;
						const auto& nb = cells[static_cast<size_t>(ny) * cw + nx];
						if (nb.energy >= nbrE && nb.darkFrac >= 0.26f)
							++dense5x5;
						if (dx == 0 && dy == 0) continue;
						const float nbSc = peakScore(nb);
						if (nbSc > sc || (nbSc == sc && (ny * cw + nx) < (cy * cw + cx))) {
							isMax = false;
							break;
						}
					}
				}
				if (isMax && dense5x5 <= 14)
					peaks.push_back({cx, cy, sc});
			}
		}
		std::sort(peaks.begin(), peaks.end(), [](const Peak2D& a, const Peak2D& b) { return a.score > b.score; });

		const float peakHalf = std::clamp(float(maxDim) / 28.0f, 56.0f, 108.0f);
		int addedPeaks = 0;
		for (const auto& pk : peaks) {
			if (addedPeaks >= 3)
				break;
			// Energy-weighted centroid in 3x3 cell patch around the peak
			double sw = 0.0, sx = 0.0, sy = 0.0;
			for (int dy = -1; dy <= 1; ++dy) {
				for (int dx = -1; dx <= 1; ++dx) {
					const auto& nb = cells[static_cast<size_t>(pk.cy + dy) * cw + (pk.cx + dx)];
					if (nb.energy >= minPeakE * 0.45f && nb.coherence <= 0.56f) {
						sw += nb.energy;
						sx += nb.energy * ((pk.cx + dx) + 0.5f) * cellSizeFull;
						sy += nb.energy * ((pk.cy + dy) + 0.5f) * cellSizeFull;
					}
				}
			}
			const float px = (sw > 0.0) ? float(sx / sw) : ((pk.cx + 0.5f) * cellSizeFull);
			const float py = (sw > 0.0) ? float(sy / sw) : ((pk.cy + 0.5f) * cellSizeFull);

			// Skip peaks already inside any Pass-1 decoded barcode BEFORE consuming a peak slot!
			bool coveredByExisting = false;
			for (const auto& b : existing) {
				const auto& p = b.position();
				int minX = std::min({p[0].x, p[1].x, p[2].x, p[3].x}) - 16;
				int maxX = std::max({p[0].x, p[1].x, p[2].x, p[3].x}) + 16;
				int minY = std::min({p[0].y, p[1].y, p[2].y, p[3].y}) - 16;
				int maxY = std::max({p[0].y, p[1].y, p[2].y, p[3].y}) + 16;
				if (px >= minX && px <= maxX && py >= minY && py <= maxY) {
					coveredByExisting = true;
					break;
				}
			}
			if (coveredByExisting)
				continue;

			bool coveredByIso = false;
			for (const auto& ex : isoCands) {
				if (std::abs(px - ex.cx) <= ex.halfU * 0.85f && std::abs(py - ex.cy) <= ex.halfV * 0.85f) {
					coveredByIso = true;
					break;
				}
			}
			if (coveredByIso)
				continue;

			ROICandidate cand;
			cand.cx = px;
			cand.cy = py;
			cand.coreHalfU = peakHalf * 0.45f;
			cand.coreHalfV = peakHalf * 0.45f;
			cand.halfU = peakHalf;
			cand.halfV = peakHalf;
			cand.angleRad = 0.0f;
			cand.coherence = cells[static_cast<size_t>(pk.cy) * cw + pk.cx].coherence;
			cand.isAnisotropic = false;
			cand.isStacked = false;
			cand.isSmall2DPeak = true;
			cand.score = pk.score;
			isoCands.push_back(cand);
			++addedPeaks;
		}
	}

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

	// Estimate border luminance robustly using median of up to 24 samples around all 4 outer edges
	// (immune to single-pixel hits on black form lines/text at 45 deg tilt!)
	uint8_t border = 240;
	{
		uint8_t samples[24];
		int cnt = 0;
		for (int s = 0; s < 6; ++s) {
			const float frac = -0.8f + 0.32f * s;
			for (int k : {-1, 1}) {
				float sx = roi.cx + (k * roi.halfU * 0.92f) * ca - (frac * roi.halfV) * sa;
				float sy = roi.cy + (k * roi.halfU * 0.92f) * sa + (frac * roi.halfV) * ca;
				if (sx >= 0 && sy >= 0 && sx < fullIv.width() && sy < fullIv.height())
					samples[cnt++] = *fullIv.data(int(sx), int(sy));
			}
			for (int k : {-1, 1}) {
				float sx = roi.cx + (frac * roi.halfU) * ca - (k * roi.halfV * 0.92f) * sa;
				float sy = roi.cy + (frac * roi.halfU) * sa + (k * roi.halfV * 0.92f) * ca;
				if (sx >= 0 && sy >= 0 && sx < fullIv.width() && sy < fullIv.height())
					samples[cnt++] = *fullIv.data(int(sx), int(sy));
			}
		}
		if (cnt > 0) {
			std::nth_element(samples, samples + cnt / 2, samples + cnt);
			border = samples[cnt / 2];
		}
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

static bool PointInsideROICore(const PointI& pt, const ROICandidate& roi, float margin = 4.0f)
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
		if (BarcodesAtSameLocation(e.position(), r.position()))
			return true;
		// Same physical single-label ROI core (for stacked labels, SplitStackedBands gives each label
		// its own tight coreHalfV so margin=4 px never reaches across an 8-30 px inter-label gap!)
		if (PointInsideROICore(Center(e.position()), roi, 4.0f) && PointInsideROICore(Center(r.position()), roi, 4.0f))
			return true;
	}
	return false;
}

static bool AlreadyCoveredByExisting(const ROICandidate& roi, const Barcodes& existing)
{
	const float ca = std::cos(roi.angleRad);
	const float sa = std::sin(roi.angleRad);
	for (const auto& b : existing) {
		const auto& p = b.position();
		float minU = 1e9f, maxU = -1e9f, minV = 1e9f, maxV = -1e9f;
		for (int i = 0; i < 4; ++i) {
			const float dx = float(p[i].x) - roi.cx;
			const float dy = float(p[i].y) - roi.cy;
			const float u = dx * ca + dy * sa;
			const float v = -dx * sa + dy * ca;
			minU = std::min(minU, u);
			maxU = std::max(maxU, u);
			minV = std::min(minV, v);
			maxV = std::max(maxV, v);
		}
		const float midU = 0.5f * (minU + maxU);
		const float midV = 0.5f * (minV + maxV);
		const float spanU = maxU - minU;
		// Only treat the whole ROI as covered if an existing barcode sits centered inside it
		// and spans most of its width (never skips a 2-label stacked ROI when only 1 label was read!)
		if (std::abs(midU) <= roi.coreHalfU * 0.45f && std::abs(midV) <= roi.coreHalfV * 0.35f &&
			spanU >= roi.coreHalfU * 0.90f)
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

// Build a sharpness-weighted composite 1D barcode image to defeat partial blur / local smudges.
// Outputs the actual vertical span [outY0, outY1] in src coordinates so decoded positions map accurately.
static Image SharpnessComposite1DROI(const ImageView& src, int& outY0, int& outY1, bool deconvolve1D = false)
{
	const int w = src.width();
	const int h = src.height();
	outY0 = 0;
	outY1 = 0;
	if (w < 32 || h < 16)
		return {};

	std::vector<float> sharp(static_cast<size_t>(w) * h, 0.0f);
	std::vector<float> rowG(h, 0.0f);
	float maxRowG = 0.0f;
	for (int y = 0; y < h; ++y) {
		const uint8_t* r = src.data(0, y);
		float* s = sharp.data() + static_cast<size_t>(y) * w;
		int64_t rg = 0;
		for (int x = 1; x < w - 1; ++x) {
			int agx = std::abs(int(r[x + 1]) - int(r[x - 1]));
			rg += agx;
			s[x] = float(agx * agx);
		}
		rowG[y] = float(rg) / float(w);
		if (rowG[y] > maxRowG)
			maxRowG = rowG[y];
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

	// Locate the actual active barcode vertical band in src (fallback to central 60%)
	int yBeg = h / 5;
	int yEnd = std::max(yBeg + 1, h - h / 5);
	if (maxRowG >= 5.0f) {
		const float thr = maxRowG * 0.50f;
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
		if (bestE - bestS >= 6) {
			const int trim = std::min(2, (bestE - bestS) / 8);
			yBeg = bestS + trim;
			yEnd = bestE - trim;
		}
	}
	const int yMid = (yBeg + yEnd) / 2;
	outY0 = yBeg;
	outY1 = std::max(yBeg + 1, yEnd - 1);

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

static Image Upscale3xROI(const ImageView& src)
{
	const int w = src.width();
	const int h = src.height();
	Image dst(w * 3, h * 3, ImageFormat::Lum);
	auto* out = const_cast<uint8_t*>(dst.data());
	for (int y = 0; y < h * 3; ++y) {
		const float fy = (y + 0.5f) / 3.0f - 0.5f;
		for (int x = 0; x < w * 3; ++x) {
			const float fx = (x + 0.5f) / 3.0f - 0.5f;
			out[y * (w * 3) + x] = SampleBilinear(src, std::clamp(fx, 0.0f, float(w - 1)), std::clamp(fy, 0.0f, float(h - 1)));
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
	const int w = crop.width();
	const int h = crop.height();
	if (w < 24 || h < 24)
		return outerBorderLum < 100;

	auto darkPctInBox = [&](int x0, int y0, int x1, int y1) -> int {
		int dark = 0, total = 0;
		for (int y = y0; y < y1; y += 2) {
			const uint8_t* r = crop.data(0, y);
			for (int x = x0; x < x1; x += 2) {
				if (r[x] < 110)
					++dark;
				++total;
			}
		}
		return total > 0 ? (dark * 100) / total : 0;
	};

	// Check 10%-trimmed box, inner 66% box, and horizontal-strip box (w/10..9w/10 x h/6..5h/6):
	// the horizontal strip excludes top/bottom white padV while keeping 10-module dark 1D quiet zones!
	const int trimPct = darkPctInBox(w / 10, h / 10, w - w / 10, h - h / 10);
	const int innerPct = darkPctInBox(w / 6, h / 6, w - w / 6, h - h / 6);
	const int stripPct = darkPctInBox(w / 10, h / 6, w - w / 10, h - h / 6);
	return (outerBorderLum < 100 && std::max({trimPct, innerPct, stripPct}) >= 45) || trimPct >= 58 || innerPct >= 56 ||
		   stripPct >= 56;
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

		// Verify quiet zones on left & right of barcode (must exist, be bright, and have no dark bar inside)
		if (xL0 < 1.5f * m0 || xR0 > float(w - 1) - 1.5f * m0)
			continue;
		const int qL0 = std::max(0, static_cast<int>(std::floor(xL0 - 3.5f * m0)));
		const int qL1 = std::max(qL0 + 1, static_cast<int>(std::floor(xL0 - 0.8f * m0)));
		const int qR0 = std::min(w - 1, static_cast<int>(std::ceil(xR0 + 0.8f * m0)));
		const int qR1 = std::min(w, static_cast<int>(std::ceil(xR0 + 3.5f * m0)));
		if (qL1 <= qL0 || qR1 <= qR0)
			continue;
		{
			float mL = 0.0f, mR = 0.0f;
			float minL = 255.0f, minR = 255.0f;
			for (int x = qL0; x < qL1; ++x) {
				mL += col[x];
				minL = std::min(minL, col[x]);
			}
			for (int x = qR0; x < qR1; ++x) {
				mR += col[x];
				minR = std::min(minR, col[x]);
			}
			mL /= (qL1 - qL0);
			mR /= (qR1 - qR0);
			const float minMean = lo + 0.78f * (hi - lo);
			const float minPx = lo + 0.45f * (hi - lo);
			if (mL < minMean || mR < minMean || minL < minPx || minR < minPx)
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

	// 1. Find ALL active barcode vertical bands (excludes human-readable text & handles stacked labels!)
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
	struct BandRange { int s, e; };
	std::vector<BandRange> bands;
	int curS = -1, gap = 0;
	for (int y = 0; y < h; ++y) {
		if (rowG[y] >= thr) {
			if (curS < 0)
				curS = y;
			gap = 0;
		} else if (curS >= 0) {
			++gap;
			if (gap >= 2) {
				int endY = y - gap + 1;
				if (endY - curS >= 8)
					bands.push_back({curS, endY});
				curS = -1;
				gap = 0;
			}
		}
	}
	if (curS >= 0) {
		int endY = h - gap;
		if (endY - curS >= 8)
			bands.push_back({curS, endY});
	}
	if (bands.empty())
		return {};

	static const Code128PSFTemplates tpl;
	const int reqMatches = std::max(2, minLineCount);
	Barcodes allOut;

	for (const auto& band : bands) {
		int bandH = band.e - band.s;
		if (bandH < 8)
			continue;
		const int trim = std::min(2, bandH / 8);
		const int y0 = band.s + trim;
		const int y1 = band.e - trim;
		bandH = y1 - y0;
		if (bandH < 6)
			continue;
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
					bd.passCount = matches;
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
		if (auto res = tryDisjointBands(2, hits2); !res.empty()) {
			allOut.push_back(std::move(res.front()));
		} else if (hits2 >= 1 && bandH >= 15) {
			int hits3 = 0;
			if (auto res = tryDisjointBands(3, hits3); !res.empty())
				allOut.push_back(std::move(res.front()));
		}
	}
	return allOut;
}
#endif

#ifdef ZXING_ENABLE_PDF417
// Zero-threshold grayscale grid-locked PSF matched-filter + erasure-aware GF(929) Reed-Solomon PDF417 fallback.
// Recovers low-DPI (150 dpi / fax200), blurred, warped, sheared, and pen/stamp-obstructed PDF417 symbols where
// binary run-length slicing (PDFDetector/PDFScanningDecoder) loses thin bars or guard rows.
struct PDF417PSFTemplates
{
	std::array<std::array<std::array<float, 17>, 929>, 3> c17{};
	std::array<std::array<std::array<float, 34>, 929>, 3> c34{};
	std::array<float, 34> start34{};
	std::array<float, 36> stop36{};

	static void BuildNormalizedHalfMod(const float* rawHalf, int lenHalf, float leftPad, float rightPad, float* outHalf)
	{
		float mean = 0.0f;
		for (int k = 0; k < lenHalf; ++k) {
			const float l = (k == 0) ? leftPad : rawHalf[k - 1];
			const float r = (k + 1 == lenHalf) ? rightPad : rawHalf[k + 1];
			outHalf[k] = 0.25f * l + 0.50f * rawHalf[k] + 0.25f * r;
			mean += outHalf[k];
		}
		mean /= float(lenHalf);
		float norm = 0.0f;
		for (int k = 0; k < lenHalf; ++k) {
			outHalf[k] -= mean;
			norm += outHalf[k] * outHalf[k];
		}
		const float inv = 1.0f / std::sqrt(norm + 1e-9f);
		for (int k = 0; k < lenHalf; ++k)
			outHalf[k] *= inv;
	}

	PDF417PSFTemplates()
	{
		const auto syms = Pdf417::CodewordDecoder::SymbolTable();
		const auto cws = Pdf417::CodewordDecoder::CodewordTable();
		for (size_t i = 0; i < syms.size(); ++i) {
			const int cwIdx = static_cast<int>(cws[i]) - 1;
			const int cl = cwIdx / 929;
			const int cw = cwIdx % 929;
			if (cl < 0 || cl >= 3 || cw < 0 || cw >= 929)
				continue;
			const uint32_t bits17 = static_cast<uint32_t>(syms[i]) | 0x10000u;
			float raw34[34];
			float raw17[17];
			for (int m = 0; m < 17; ++m) {
				const float v = ((bits17 >> (16 - m)) & 1u) ? -1.0f : 1.0f;
				raw17[m] = v;
				raw34[2 * m] = v;
				raw34[2 * m + 1] = v;
			}
			// Left neighbor ends with white space (+1), right neighbor starts with black bar (-1)
			BuildNormalizedHalfMod(raw34, 34, 1.0f, -1.0f, c34[cl][cw].data());
			// Coarse 17-module PSF template (fast screening)
			float mean17 = 0.0f;
			for (int m = 0; m < 17; ++m) {
				const float l = (m == 0) ? 1.0f : raw17[m - 1];
				const float r = (m == 16) ? -1.0f : raw17[m + 1];
				c17[cl][cw][m] = 0.15f * l + 0.70f * raw17[m] + 0.15f * r;
				mean17 += c17[cl][cw][m];
			}
			mean17 /= 17.0f;
			float n17 = 0.0f;
			for (int m = 0; m < 17; ++m) {
				c17[cl][cw][m] -= mean17;
				n17 += c17[cl][cw][m] * c17[cl][cw][m];
			}
			const float inv17 = 1.0f / std::sqrt(n17 + 1e-9f);
			for (int m = 0; m < 17; ++m)
				c17[cl][cw][m] *= inv17;
		}
		// Start pattern: 8B 1W 1B 1W 1B 1W 1B 3W (17 modules)
		{
			constexpr int pat[8] = {8, 1, 1, 1, 1, 1, 1, 3};
			float raw[34];
			int pos = 0;
			for (int j = 0; j < 8; ++j) {
				const float v = (j % 2 == 0) ? -1.0f : 1.0f;
				for (int k = 0; k < pat[j] * 2; ++k)
					raw[pos++] = v;
			}
			BuildNormalizedHalfMod(raw, 34, 1.0f, -1.0f, start34.data());
		}
		// Stop pattern: 7B 1W 1B 3W 1B 1W 1B 2W 1B (18 modules)
		{
			constexpr int pat[9] = {7, 1, 1, 3, 1, 1, 1, 2, 1};
			float raw[36];
			int pos = 0;
			for (int j = 0; j < 9; ++j) {
				const float v = (j % 2 == 0) ? -1.0f : 1.0f;
				for (int k = 0; k < pat[j] * 2; ++k)
					raw[pos++] = v;
			}
			BuildNormalizedHalfMod(raw, 36, 1.0f, 1.0f, stop36.data());
		}
	}
};

static bool DecodePDF417MatchedFilterOneDir(const ImageView& src, const PDF417PSFTemplates& tpl, BarcodeData& outData,
											bool& outStrongRightSideUp, bool& outSawWideBar)
{
	outStrongRightSideUp = false;
	outSawWideBar = false;
	const int w = src.width(), h = src.height();
	if (w < 110 || h < 24 || w > h * 16)
		return false;

	// 1. Find active vertical barcode span [yTop, yBot]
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
		return false;

	const float rowThr = maxRowG * 0.30f;
	int yTop = 0, yBot = 0, curS = -1, gap = 0;
	for (int y = 0; y < h; ++y) {
		if (rowG[y] >= rowThr) {
			if (curS < 0)
				curS = y;
			gap = 0;
		} else if (curS >= 0) {
			if (++gap >= 6) {
				int endY = y - gap + 1;
				if (endY - curS > yBot - yTop) {
					yTop = curS;
					yBot = endY;
				}
				curS = -1;
				gap = 0;
			}
		}
	}
	if (curS >= 0) {
		int endY = h - gap;
		if (endY - curS > yBot - yTop) {
			yTop = curS;
			yBot = endY;
		}
	}
	const int spanH = yBot - yTop;
	if (spanH < 18)
		return false;

	auto sampleProf = [](const std::vector<float>& prof, float fx) -> float {
		const int pw = Size(prof);
		fx = std::clamp(fx, 0.0f, float(pw - 1));
		int ix = std::min(static_cast<int>(fx), pw - 2);
		float t = fx - ix;
		return prof[ix] + t * (prof[ix + 1] - prof[ix]);
	};

	auto corrTemplate = [&](const std::vector<float>& prof, float x0, float modW, const float* tVec, int lenHalf) -> float {
		float v[36];
		float mean = 0.0f;
		for (int k = 0; k < lenHalf; ++k) {
			v[k] = sampleProf(prof, x0 + (k * 0.5f + 0.25f) * modW);
			mean += v[k];
		}
		mean /= float(lenHalf);
		float norm = 0.0f, dot = 0.0f;
		for (int k = 0; k < lenHalf; ++k) {
			v[k] -= mean;
			norm += v[k] * v[k];
			dot += v[k] * tVec[k];
		}
		return (norm > 1e-4f) ? (dot / std::sqrt(norm)) : -1.0f;
	};

	// 2. Per-slice Start & Stop guard lock (tolerates tilt, shear, warp, and partial pen/stamp obstruction!)
	const int nSlices = std::clamp(spanH / 16, 4, 10);
	struct GuardHit { float y, x, m, corr; };
	std::vector<GuardHit> startHits, stopHits;
	startHits.reserve(nSlices);
	stopHits.reserve(nSlices);

	std::vector<float> prof(w);
	for (int s = 0; s < nSlices; ++s) {
		const int sy0 = yTop + (s * spanH) / nSlices;
		const int sy1 = yTop + ((s + 1) * spanH) / nSlices;
		const int cnt = std::max(1, sy1 - sy0);
		for (int x = 0; x < w; ++x) {
			int sum = 0;
			for (int y = sy0; y < sy1; ++y)
				sum += *src.data(x, y);
			prof[x] = float(sum) / float(cnt);
		}
		float lo = 255.0f, hi = 0.0f;
		for (int x = w / 16; x < w - w / 16; ++x) {
			lo = std::min(lo, prof[x]);
			hi = std::max(hi, prof[x]);
		}
		if (hi - lo < 30.0f)
			continue;
		const float mid = lo + 0.55f * (hi - lo);
		const float sliceY = 0.5f * (sy0 + sy1);

		// Find candidate wide black bar for Start (8 modules) in left 42%
		{
			GuardHit best{sliceY, 0, 0, 0.0f};
			int tried = 0;
			const int maxLX = (w * 42) / 100;
			for (int x = 1; x < maxLX && tried < 4; ++x) {
				if (prof[x] >= mid)
					continue;
				int x0 = x;
				int brightGap = 0;
				while (x < maxLX) {
					if (prof[x] < mid) {
						brightGap = 0;
					} else if (++brightGap > 1) {
						x -= brightGap - 1;
						break;
					}
					++x;
				}
				const int runW = x - x0;
				if (runW < 7 || runW > 68)
					continue;
				outSawWideBar = true;
				++tried;
				const float m0 = float(runW) / 8.0f;
				if (m0 < 1.0f || m0 > 8.5f)
					continue;
				for (int ix = -2; ix <= 2; ++ix) {
					const float cx = x0 + ix * 0.35f * m0;
					for (int im = -2; im <= 2; ++im) {
						const float cm = m0 * (1.0f + im * 0.05f);
						const float sc = corrTemplate(prof, cx, cm, tpl.start34.data(), 34);
						if (sc > best.corr)
							best = {sliceY, cx, cm, sc};
					}
				}
			}
			if (best.corr >= 0.74f) {
				// Fine refinement
				const float bx = best.x, bm = best.m;
				for (int ix = -2; ix <= 2; ++ix)
					for (int im = -2; im <= 2; ++im) {
						const float cx = bx + ix * 0.12f * bm;
						const float cm = bm * (1.0f + im * 0.018f);
						const float sc = corrTemplate(prof, cx, cm, tpl.start34.data(), 34);
						if (sc > best.corr)
							best = {sliceY, cx, cm, sc};
					}
				if (best.corr >= 0.77f)
					startHits.push_back(best);
			}
		}

		// Find candidate wide black bar for Stop (7 modules) in right 42%
		{
			GuardHit best{sliceY, 0, 0, 0.0f};
			int tried = 0;
			const int minRX = (w * 58) / 100;
			for (int x = w - 2; x > minRX && tried < 4; --x) {
				if (prof[x] >= mid)
					continue;
				int x1 = x;
				int brightGap = 0;
				while (x > minRX) {
					if (prof[x] < mid) {
						brightGap = 0;
					} else if (++brightGap > 1) {
						x += brightGap - 1;
						break;
					}
					--x;
				}
				const int runW = x1 - x;
				if (runW < 6 || runW > 60)
					continue;
				outSawWideBar = true;
				++tried;
				const float x0 = float(x + 1);
				const float m0 = float(runW) / 7.0f;
				if (m0 < 1.0f || m0 > 8.5f)
					continue;
				for (int ix = -2; ix <= 2; ++ix) {
					const float cx = x0 + ix * 0.35f * m0;
					for (int im = -2; im <= 2; ++im) {
						const float cm = m0 * (1.0f + im * 0.05f);
						const float sc = corrTemplate(prof, cx, cm, tpl.stop36.data(), 36);
						if (sc > best.corr)
							best = {sliceY, cx, cm, sc};
					}
				}
			}
			if (best.corr >= 0.72f) {
				const float bx = best.x, bm = best.m;
				for (int ix = -2; ix <= 2; ++ix)
					for (int im = -2; im <= 2; ++im) {
						const float cx = bx + ix * 0.12f * bm;
						const float cm = bm * (1.0f + im * 0.018f);
						const float sc = corrTemplate(prof, cx, cm, tpl.stop36.data(), 36);
						if (sc > best.corr)
							best = {sliceY, cx, cm, sc};
					}
				if (best.corr >= 0.75f)
					stopHits.push_back(best);
			}
		}
	}

	if (startHits.empty() || stopHits.empty() || Size(startHits) + Size(stopHits) < 4)
		return false;

	float bestStartCorr = 0.0f, bestStopCorr = 0.0f;
	for (const auto& g : startHits) bestStartCorr = std::max(bestStartCorr, g.corr);
	for (const auto& g : stopHits) bestStopCorr = std::max(bestStopCorr, g.corr);
	// Reject weak 1D/text clutter fast (< 0.05 ms) while allowing one partially damaged side if the other is crisp
	if (std::max(bestStartCorr, bestStopCorr) < 0.82f || std::min(bestStartCorr, bestStopCorr) < 0.75f)
		return false;

	auto medianOf = [](std::vector<float> v) -> float {
		std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
		return v[v.size() / 2];
	};

	// Robust median module width from start, stop, and combined guard detections
	std::vector<float> msL, msR, msAll;
	for (const auto& g : startHits) { msL.push_back(g.m); msAll.push_back(g.m); }
	for (const auto& g : stopHits) { msR.push_back(g.m); msAll.push_back(g.m); }
	const float modWL = medianOf(msL);
	const float modWR = medianOf(msR);
	float modW = medianOf(msAll);

	// Fit robust Theil-Sen line (x = x0 + slope * (y - yMid)) for left codeword start & right codeword end,
	// rejecting outlier slices damaged by pen/stamp!
	const float yMid = 0.5f * (yTop + yBot);
	auto fitEdge = [&](const std::vector<GuardHit>& hits, float addMods, float mRef, float& outXMid, float& outSlope,
					   std::vector<std::pair<float, float>>& inliers) -> bool {
		if (hits.empty())
			return false;
		if (hits.size() == 1) {
			outXMid = hits[0].x + addMods * mRef;
			outSlope = 0.0f;
			inliers = {{hits[0].y, outXMid}};
			return true;
		}
		std::vector<float> slopes;
		for (size_t i = 0; i < hits.size(); ++i)
			for (size_t j = i + 1; j < hits.size(); ++j)
				if (std::abs(hits[j].y - hits[i].y) >= 4.0f) {
					float sl = (hits[j].x - hits[i].x) / (hits[j].y - hits[i].y);
					if (std::abs(sl) < 0.25f)
						slopes.push_back(sl);
				}
		outSlope = slopes.empty() ? 0.0f : medianOf(slopes);
		std::vector<float> xs;
		for (const auto& g : hits)
			xs.push_back((g.x + addMods * mRef) - outSlope * (g.y - yMid));
		outXMid = medianOf(xs);
		inliers.clear();
		for (const auto& g : hits) {
			const float gx = g.x + addMods * mRef;
			const float pred = outXMid + outSlope * (g.y - yMid);
			if (std::abs(gx - pred) <= std::max(3.5f, 2.0f * mRef))
				inliers.push_back({g.y, gx});
		}
		return !inliers.empty();
	};

	float xCWStartMid = 0, slopeL = 0, xCWEndMid = 0, slopeR = 0;
	std::vector<std::pair<float, float>> inliersL, inliersR;
	if (!fitEdge(startHits, 17.0f, modWL, xCWStartMid, slopeL, inliersL) ||
		!fitEdge(stopHits, 0.0f, modWR, xCWEndMid, slopeR, inliersR))
		return false;

	const float cwSpan = xCWEndMid - xCWStartMid;
	if (cwSpan < 45.0f * modW)
		return false;
	int totalCols = static_cast<int>(std::lround(cwSpan / (17.0f * modW)));
	if (totalCols < 3 || totalCols > 32)
		return false;
	modW = cwSpan / (17.0f * float(totalCols));

	auto evalEdge = [](float y, float xMid, float slope, float yMidRef, const std::vector<std::pair<float, float>>& pts) -> float {
		if (pts.size() >= 4) {
			// Piecewise-linear interpolation across valid slice detections (follows warp curves!)
			if (y <= pts.front().first)
				return pts.front().second + slope * (y - pts.front().first);
			if (y >= pts.back().first)
				return pts.back().second + slope * (y - pts.back().first);
			for (size_t i = 0; i + 1 < pts.size(); ++i) {
				if (y >= pts[i].first && y <= pts[i + 1].first) {
					float t = (y - pts[i].first) / std::max(1e-3f, pts[i + 1].first - pts[i].first);
					return pts[i].second + t * (pts[i + 1].second - pts[i].second);
				}
			}
		}
		return xMid + slope * (y - yMidRef);
	};

	// 3. Per-column vertical shear estimation via height-filtered Theil-Sen linear fit (immune to scribbles & zero endpoint bias!)
	const int nZones = std::clamp(totalCols, 3, 12);
	std::vector<float> zoneYShift(nZones, 0.0f);
	float yTopRef = float(yTop), yBotRef = float(yBot);
	{
		std::vector<float> zMid(nZones, yMid), zTop(nZones, float(yTop)), zBot(nZones, float(yBot)), zH(nZones, 0.0f);
		std::vector<uint8_t> zValid(nZones, 0);
		std::vector<float> zRowG(h, 0.0f);
		std::vector<float> heights;
		for (int z = 0; z < nZones; ++z) {
			const int zx0 = std::clamp(static_cast<int>(xCWStartMid + (cwSpan * z) / nZones), 1, w - 2);
			const int zx1 = std::clamp(static_cast<int>(xCWStartMid + (cwSpan * (z + 1)) / nZones), zx0 + 1, w - 1);
			float zMaxG = 0.0f;
			for (int y = 0; y < h; ++y) {
				const uint8_t* r = src.data(0, y);
				int64_t g = 0;
				for (int x = zx0; x < zx1; ++x)
					g += std::abs(int(r[x + 1]) - int(r[x - 1]));
				zRowG[y] = float(g) / float(zx1 - zx0);
				if (zRowG[y] > zMaxG)
					zMaxG = zRowG[y];
			}
			if (zMaxG < 6.0f)
				continue;
			const float zThr = zMaxG * 0.34f;
			int bestT = -1, bestB = -1, cS = -1, cGap = 0;
			for (int y = 0; y < h; ++y) {
				if (zRowG[y] >= zThr) {
					if (cS < 0) cS = y;
					cGap = 0;
				} else if (cS >= 0) {
					if (++cGap >= 6) {
						int eY = y - cGap + 1;
						if (eY - cS > bestB - bestT) { bestT = cS; bestB = eY; }
						cS = -1; cGap = 0;
					}
				}
			}
			if (cS >= 0) {
				int eY = h - cGap;
				if (eY - cS > bestB - bestT) { bestT = cS; bestB = eY; }
			}
			if (bestT >= 0 && bestB - bestT >= 16) {
				zTop[z] = float(bestT);
				zBot[z] = float(bestB);
				zMid[z] = 0.5f * (bestT + bestB);
				zH[z] = float(bestB - bestT);
				zValid[z] = 1;
				heights.push_back(zH[z]);
			}
		}
		if (heights.size() >= 3) {
			const float medH = medianOf(heights);
			std::vector<int> goodZ;
			for (int z = 0; z < nZones; ++z) {
				if (zValid[z] && zH[z] >= 0.85f * medH && zH[z] <= 1.15f * medH)
					goodZ.push_back(z);
				else
					zValid[z] = 0;
			}
			if (goodZ.size() >= 3) {
				std::vector<float> zSlopes;
				for (size_t i = 0; i < goodZ.size(); ++i)
					for (size_t j = i + 1; j < goodZ.size(); ++j)
						zSlopes.push_back((zMid[goodZ[j]] - zMid[goodZ[i]]) / float(goodZ[j] - goodZ[i]));
				const float zSlope = zSlopes.empty() ? 0.0f : medianOf(zSlopes);
				const float zCenter = 0.5f * float(nZones - 1);
				// Suppress tiny noise slopes on flat barcodes (< 1.5 px across entire width)
				const float effSlope = (std::abs(zSlope) * float(nZones - 1) >= 1.5f) ? zSlope : 0.0f;
				for (int z = 0; z < nZones; ++z)
					zoneYShift[z] = effSlope * (float(z) - zCenter);
				std::vector<float> topRefs, botRefs;
				for (int z : goodZ) {
					topRefs.push_back(zTop[z] - zoneYShift[z]);
					botRefs.push_back(zBot[z] - zoneYShift[z]);
				}
				yTopRef = medianOf(topRefs);
				yBotRef = medianOf(botRefs);
			}
		}
	}

	auto colYShift = [&](float colFrac) -> float {
		float fz = std::clamp(colFrac * float(nZones) - 0.5f, 0.0f, float(nZones - 1));
		int iz = std::min(static_cast<int>(fz), nZones - 2);
		float t = fz - iz;
		return zoneYShift[iz] + t * (zoneYShift[iz + 1] - zoneYShift[iz]);
	};

	const float refSpanH = yBotRef - yTopRef;
	if (refSpanH < 14.0f)
		return false;

	// Compute warp-compensated vertical row-transition difference profile rowDiff[y]
	std::vector<float> rowDiff(h, 0.0f);
	const int rdY0 = std::max(1, static_cast<int>(std::floor(yTopRef)) - 6);
	const int rdY1 = std::min(h - 1, static_cast<int>(std::ceil(yBotRef)) + 6);
	for (int y = rdY0; y < rdY1; ++y) {
		double diffSum = 0.0;
		int cnt = 0;
		for (int z = 0; z < nZones; ++z) {
			const int sy = static_cast<int>(std::lround(y + zoneYShift[z]));
			if (sy <= 0 || sy >= h - 1)
				continue;
			const int zx0 = std::clamp(static_cast<int>(xCWStartMid + (cwSpan * z) / nZones), 0, w - 1);
			const int zx1 = std::clamp(static_cast<int>(xCWStartMid + (cwSpan * (z + 1)) / nZones), zx0 + 1, w);
			const uint8_t* rm = src.data(0, sy - 1);
			const uint8_t* rc = src.data(0, sy);
			for (int x = zx0; x < zx1; x += 2) {
				diffSum += std::abs(int(rc[x]) - int(rm[x]));
				++cnt;
			}
		}
		if (cnt > 0)
			rowDiff[y] = static_cast<float>(diffSum / cnt);
	}

	auto sampleRD = [&](float fy) -> float {
		if (fy < 0.0f || fy >= float(h - 1))
			return 0.0f;
		int iy = static_cast<int>(fy);
		float t = fy - iy;
		return rowDiff[iy] + t * (rowDiff[iy + 1] - rowDiff[iy]);
	};

	// Comb-filter search for exact PDF417 row height hRow & phase y0
	const float minHRow = std::max(2.0f, 1.8f * modW);
	const float maxHRow = std::min(refSpanH / 3.0f, 5.5f * modW);
	if (maxHRow <= minHRow)
		return false;

	auto scoreComb = [&](float hRow, float y0) -> float {
		float bSum = 0.0f, mSum = 0.0f;
		int n = 0;
		for (float ry = y0; ry <= yBotRef + 0.5f * hRow; ry += hRow) {
			bSum += sampleRD(ry);
			if (ry + 0.5f * hRow <= yBotRef)
				mSum += sampleRD(ry + 0.5f * hRow);
			++n;
		}
		if (n < 3)
			return -1e9f;
		return (bSum - 0.95f * mSum) / float(n);
	};

	struct CombPeak { float hRow, y0, sc; };
	std::vector<CombPeak> topPeaks;
	for (float hr = minHRow; hr <= maxHRow; hr += 0.14f) {
		float bestSc = -1e9f, bestY0 = yTopRef;
		const float y0Lo = yTopRef - 0.5f * hr;
		const float y0Hi = yTopRef + 0.8f * hr;
		for (float y0 = y0Lo; y0 <= y0Hi; y0 += std::max(0.25f, hr * 0.08f)) {
			float sc = scoreComb(hr, y0);
			if (sc > bestSc) {
				bestSc = sc;
				bestY0 = y0;
			}
		}
		topPeaks.push_back({hr, bestY0, bestSc});
	}
	if (topPeaks.empty())
		return false;
	std::sort(topPeaks.begin(), topPeaks.end(), [](const CombPeak& a, const CombPeak& b) { return a.sc > b.sc; });

	// Refine top 2 distinct row-height hypotheses + ensure canonical ~3:1 ratio is always represented
	std::vector<CombPeak> candGrid;
	for (const auto& pk : topPeaks) {
		bool distinct = true;
		for (const auto& ex : candGrid)
			if (std::abs(ex.hRow - pk.hRow) < std::max(0.35f, 0.14f * pk.hRow))
				distinct = false;
		if (!distinct)
			continue;
		CombPeak best = pk;
		for (float dhr = -0.14f; dhr <= 0.14f; dhr += 0.02f) {
			float hr = pk.hRow + dhr;
			if (hr < minHRow) continue;
			for (float dy = -0.6f; dy <= 0.6f; dy += 0.15f) {
				float sc = scoreComb(hr, pk.y0 + dy);
				if (sc > best.sc)
					best = {hr, pk.y0 + dy, sc};
			}
		}
		candGrid.push_back(best);
		if (candGrid.size() >= 2)
			break;
	}
	bool hasCanon = false;
	for (const auto& ex : candGrid)
		if (ex.hRow >= 2.4f * modW && ex.hRow <= 3.6f * modW)
			hasCanon = true;
	if (!hasCanon) {
		for (const auto& pk : topPeaks) {
			if (pk.hRow >= 2.4f * modW && pk.hRow <= 3.6f * modW) {
				CombPeak best = pk;
				for (float dhr = -0.14f; dhr <= 0.14f; dhr += 0.02f) {
					float hr = pk.hRow + dhr;
					if (hr < minHRow) continue;
					for (float dy = -0.6f; dy <= 0.6f; dy += 0.15f) {
						float sc = scoreComb(hr, pk.y0 + dy);
						if (sc > best.sc)
							best = {hr, pk.y0 + dy, sc};
					}
				}
				candGrid.push_back(best);
				break;
			}
		}
	}

	// Fast 2-stage cluster-restricted cell demodulator
	auto sampleCell = [&](float x0, float mCell, float ya, float yb, float v17[17], float v34[34]) -> bool {
		int iy0 = std::clamp(static_cast<int>(std::floor(ya)), 0, h - 1);
		int iy1 = std::clamp(static_cast<int>(std::ceil(yb)), iy0 + 1, h);
		const int ny = iy1 - iy0;
		float mean34 = 0.0f;
		for (int k = 0; k < 34; ++k) {
			const float fx = std::clamp(x0 + (k * 0.5f + 0.25f) * mCell, 0.0f, float(w - 1));
			const int ix = std::min(static_cast<int>(fx), w - 2);
			const float tx = fx - ix;
			float sum = 0.0f;
			for (int y = iy0; y < iy1; ++y) {
				const uint8_t* r = src.data(0, y);
				sum += r[ix] + tx * (r[ix + 1] - r[ix]);
			}
			v34[k] = sum / float(ny);
			mean34 += v34[k];
		}
		mean34 /= 34.0f;
		float norm34 = 0.0f;
		for (int k = 0; k < 34; ++k) {
			v34[k] -= mean34;
			norm34 += v34[k] * v34[k];
		}
		if (norm34 < 1e-3f)
			return false;
		const float inv34 = 1.0f / std::sqrt(norm34);
		for (int k = 0; k < 34; ++k)
			v34[k] *= inv34;

		float mean17 = 0.0f;
		for (int m = 0; m < 17; ++m) {
			v17[m] = 0.5f * (v34[2 * m] + v34[2 * m + 1]);
			mean17 += v17[m];
		}
		mean17 /= 17.0f;
		float norm17 = 0.0f;
		for (int m = 0; m < 17; ++m) {
			v17[m] -= mean17;
			norm17 += v17[m] * v17[m];
		}
		if (norm17 < 1e-4f)
			return false;
		const float inv17 = 1.0f / std::sqrt(norm17);
		for (int m = 0; m < 17; ++m)
			v17[m] *= inv17;
		return true;
	};

	auto matchCluster = [&](const float v17[17], const float v34[34], int cl, int& outCw) -> float {
		// Stage A: screen 929 patterns with 17-module dot product -> top 8
		int topIdx[8] = {0, 1, 2, 3, 4, 5, 6, 7};
		float topVal[8] = {-2, -2, -2, -2, -2, -2, -2, -2};
		float worstTop = -2.0f;
		int worstPos = 0;
		const auto& c17 = tpl.c17[cl];
		for (int cw = 0; cw < 929; ++cw) {
			const float* t = c17[cw].data();
			float d = 0.0f;
			for (int m = 0; m < 17; ++m)
				d += t[m] * v17[m];
			if (d > worstTop) {
				topVal[worstPos] = d;
				topIdx[worstPos] = cw;
				worstTop = topVal[0];
				worstPos = 0;
				for (int j = 1; j < 8; ++j)
					if (topVal[j] < worstTop) {
						worstTop = topVal[j];
						worstPos = j;
					}
			}
		}
		// Stage B: refine top 8 with exact 34-half-module PSF dot product
		float bestCorr = -2.0f;
		int bestCw = 0;
		const auto& c34 = tpl.c34[cl];
		for (int j = 0; j < 8; ++j) {
			const int cw = topIdx[j];
			const float* t = c34[cw].data();
			float d = 0.0f;
			for (int k = 0; k < 34; ++k)
				d += t[k] * v34[k];
			if (d > bestCorr) {
				bestCorr = d;
				bestCw = cw;
			}
		}
		outCw = bestCw;
		return bestCorr;
	};

	// 4. For each candidate row-grid hypothesis, read Row Indicators -> vote metadata -> Theil-Sen lock (yRow0, hRow) -> demodulate -> erasure RS!
	for (const auto& grid : candGrid) {
		float hRow = grid.hRow;
		const float y0 = grid.y0;
		const int estRows = std::clamp(static_cast<int>(std::lround((yBotRef - y0) / hRow)), 3, 90);

		struct IndObs {
			int side; // 0 = left, 1 = right
			int rowNum;
			int k;
			int indVal;
			float yCenter;
			float corr;
		};
		std::vector<IndObs> obs;
		obs.reserve(estRows * 2);

		// Vote on metadata from Left (col 0) & Right (col totalCols - 1) Row Indicators across all estRows
		std::array<int, 31> upperVotes{};
		std::array<int, 3> lowerVotes{};
		std::array<int, 9> ecVotes{};
		std::array<int, 31> colVotes{};

		for (int r = 0; r < estRows; ++r) {
			const float ryMid = y0 + (r + 0.5f) * hRow;
			const float xL = evalEdge(ryMid + colYShift(0.0f), xCWStartMid, slopeL, yMid, inliersL);
			const float xR = evalEdge(ryMid + colYShift(1.0f), xCWEndMid, slopeR, yMid, inliersR);
			const float mCell = (xR - xL) / (17.0f * float(totalCols));
			if (mCell < 0.9f || mCell > 9.0f)
				continue;

			for (int side = 0; side < 2; ++side) {
				const bool isLeft = (side == 0);
				const float colFrac = isLeft ? (0.5f / totalCols) : ((totalCols - 0.5f) / totalCols);
				const float ys = colYShift(colFrac);
				const float ya = y0 + r * hRow + ys + 0.16f * hRow;
				const float yb = y0 + (r + 1) * hRow + ys - 0.16f * hRow;
				const float xCell = isLeft ? xL : (xR - 17.0f * mCell);
				float v17[17], v34[34];
				if (!sampleCell(xCell, mCell, ya, yb, v17, v34))
					continue;
				int bestCw = 0, bestCl = 0;
				float bestC = -2.0f;
				for (int cl = 0; cl < 3; ++cl) {
					int cw = 0;
					float sc = matchCluster(v17, v34, cl, cw);
					if (sc > bestC) {
						bestC = sc;
						bestCw = cw;
						bestCl = cl;
					}
				}
				if (bestC < 0.72f)
					continue;
				const int rowNum = (bestCw / 30) * 3 + bestCl;
				const int indVal = bestCw % 30;
				if (rowNum < 0 || rowNum >= 90)
					continue;
				const int k = isLeft ? (rowNum % 3) : ((rowNum + 2) % 3);
				obs.push_back({side, rowNum, k, indVal, ryMid, bestC});
				if (k == 0 && indVal <= 30)
					upperVotes[indVal]++;
				else if (k == 1) {
					int ec = indVal / 3;
					int lo = indVal % 3;
					if (ec >= 0 && ec <= 8) ecVotes[ec]++;
					if (lo >= 0 && lo <= 2) lowerVotes[lo]++;
				} else if (k == 2 && indVal + 1 <= 30) {
					colVotes[indVal + 1]++;
				}
			}
		}

		auto argMax = [](const auto& arr, int startIdx = 0) -> std::pair<int, int> {
			int bestI = startIdx, bestV = 0;
			for (int i = startIdx; i < Size(arr); ++i)
				if (arr[i] > bestV) {
					bestV = arr[i];
					bestI = i;
				}
			return {bestI, bestV};
		};

		auto [upperIdx, upperCnt] = argMax(upperVotes, 0);
		auto [lowerIdx, lowerCnt] = argMax(lowerVotes, 0);
		auto [ecLevel, ecCnt] = argMax(ecVotes, 0);
		auto [votedCols, colCnt] = argMax(colVotes, 1);
		if (upperCnt < 2 || ecCnt < 2 || obs.size() < 4)
			continue;

		outStrongRightSideUp = true;

		const int numRows = upperIdx * 3 + 1 + (lowerCnt > 0 ? lowerIdx : 0);
		const int numDataCols = (colCnt >= 2) ? votedCols : (totalCols - 2);
		if (numRows < 3 || numRows > 90 || numDataCols < 1 || numDataCols > 30)
			continue;
		const int effTotalCols = numDataCols + 2;
		const int N = numRows * numDataCols;
		const int numECC = 1 << (ecLevel + 1);
		if (N < 4 || N > 928 || numECC < 2 || numECC >= N)
			continue;

		// Check whether both edges are valid OR one edge was corrupted by a pen stroke/clip (anchorMode: 0=both, 1=left, 2=right)
		int leftConsistent = 0, rightConsistent = 0;
		for (const auto& o : obs) {
			bool matchMeta = false;
			if (o.k == 0 && o.indVal == upperIdx) matchMeta = true;
			else if (o.k == 1 && (o.indVal / 3) == ecLevel && (lowerCnt == 0 || (o.indVal % 3) == lowerIdx)) matchMeta = true;
			else if (o.k == 2 && o.indVal + 1 == numDataCols) matchMeta = true;
			if (matchMeta) {
				if (o.side == 0) ++leftConsistent;
				else ++rightConsistent;
			}
		}

		int anchorMode = 0; // 0 = both edges, 1 = anchor left edge + modWL, 2 = anchor right edge + modWR
		float anchorModW = modW;
		if (std::abs(effTotalCols - totalCols) > 1) {
			if (colCnt < 4)
				continue;
			if (leftConsistent >= rightConsistent + 3 && leftConsistent >= 4) {
				anchorMode = 1;
				anchorModW = modWL;
			} else if (rightConsistent >= leftConsistent + 3 && rightConsistent >= 4) {
				anchorMode = 2;
				anchorModW = modWR;
			} else {
				continue;
			}
		}

		// Filter indicator observations to the trusted side(s) and fit exact (yRow0, hRow) via Theil-Sen regression!
		// This eliminates top-row offset cutoffs AND removes cumulative 0.04 px/row drift over 32-row KV symbols!
		std::vector<const IndObs*> goodObs;
		for (const auto& o : obs) {
			if (anchorMode == 1 && o.side != 0) continue;
			if (anchorMode == 2 && o.side != 1) continue;
			if (o.rowNum >= numRows) continue;
			bool matchMeta = false;
			if (o.k == 0 && o.indVal == upperIdx) matchMeta = true;
			else if (o.k == 1 && (o.indVal / 3) == ecLevel) matchMeta = true;
			else if (o.k == 2 && o.indVal + 1 == numDataCols) matchMeta = true;
			if (matchMeta)
				goodObs.push_back(&o);
		}
		if (goodObs.size() < 4)
			continue;

		std::vector<float> rowSlopes;
		const int minDr = std::max(2, numRows / 3);
		for (size_t i = 0; i < goodObs.size(); ++i) {
			for (size_t j = i + 1; j < goodObs.size(); ++j) {
				if (goodObs[j]->side != goodObs[i]->side)
					continue;
				const int dr = goodObs[j]->rowNum - goodObs[i]->rowNum;
				if (std::abs(dr) < minDr)
					continue;
				const float sl = (goodObs[j]->yCenter - goodObs[i]->yCenter) / float(dr);
				if (sl >= hRow * 0.85f && sl <= hRow * 1.15f)
					rowSlopes.push_back(sl);
			}
		}
		if (!rowSlopes.empty())
			hRow = medianOf(rowSlopes);

		std::vector<float> yRow0Cands;
		for (const auto* o : goodObs)
			yRow0Cands.push_back(o->yCenter - (o->rowNum + 0.5f) * hRow);
		const float yRow0 = medianOf(yRow0Cands);

		int inlierRows = 0;
		for (const auto* o : goodObs) {
			const float predY = yRow0 + (o->rowNum + 0.5f) * hRow;
			if (std::abs(o->yCenter - predY) <= 0.40f * hRow)
				++inlierRows;
		}
		if (inlierRows < 4)
			continue;
		if (yRow0 < -4.0f * hRow || yRow0 + numRows * hRow > float(h) + 4.0f * hRow)
			continue;

		// If anchored from one side (corrupted opposite guard), fine-tune anchorModW by matching the opposite indicator column!
		if (anchorMode != 0) {
			float bestScore = -1e9f, bestM = anchorModW;
			for (int im = -5; im <= 5; ++im) {
				const float testM = anchorModW * (1.0f + im * 0.008f);
				const float testCW = 17.0f * testM;
				float scSum = 0.0f;
				int scCnt = 0;
				const int rStep = std::max(1, numRows / 8);
				for (int r = 0; r < numRows; r += rStep) {
					const int cl = r % 3;
					const float ryMid = yRow0 + (r + 0.5f) * hRow;
					const float ys = colYShift(anchorMode == 1 ? 0.95f : 0.05f);
					const float ya = yRow0 + r * hRow + ys + 0.16f * hRow;
					const float yb = yRow0 + (r + 1) * hRow + ys - 0.16f * hRow;
					float xTest = 0.0f;
					if (anchorMode == 1) {
						const float xL = evalEdge(ryMid + colYShift(0.0f), xCWStartMid, slopeL, yMid, inliersL);
						xTest = xL + float(effTotalCols - 1) * testCW;
					} else {
						const float xR = evalEdge(ryMid + colYShift(1.0f), xCWEndMid, slopeR, yMid, inliersR);
						xTest = xR - float(effTotalCols) * testCW;
					}
					if (xTest < 0.0f || xTest + testCW > float(w))
						continue;
					float v17[17], v34[34];
					if (sampleCell(xTest, testM, ya, yb, v17, v34)) {
						int cw = 0;
						scSum += matchCluster(v17, v34, cl, cw);
						++scCnt;
					}
				}
				if (scCnt >= 3 && scSum / float(scCnt) > bestScore) {
					bestScore = scSum / float(scCnt);
					bestM = testM;
				}
			}
			anchorModW = bestM;
		}

		// 5-6. Demodulate all N codewords + progressive erasure-aware GF(929) Reed-Solomon decoding.
		//      Pass A: fast linear/sheared grid. Pass B (only if Pass A fails): chained per-band 2D warp tracker!
		auto matchCluster17 = [&](const float v17[17], int cl) -> float {
			float best = -2.0f;
			const auto& c17 = tpl.c17[cl];
			for (int cw = 0; cw < 929; ++cw) {
				const float* t = c17[cw].data();
				float d = 0.0f;
				for (int m = 0; m < 17; ++m)
					d += t[m] * v17[m];
				if (d > best)
					best = d;
			}
			return best;
		};

		auto evalRowEdges = [&](float ryMid, float& outXL, float& outXR) {
			if (anchorMode == 0) {
				outXL = evalEdge(ryMid + colYShift(0.0f), xCWStartMid, slopeL, yMid, inliersL);
				outXR = evalEdge(ryMid + colYShift(1.0f), xCWEndMid, slopeR, yMid, inliersR);
			} else if (anchorMode == 1) {
				outXL = evalEdge(ryMid + colYShift(0.0f), xCWStartMid, slopeL, yMid, inliersL);
				outXR = outXL + float(effTotalCols) * 17.0f * anchorModW;
			} else {
				outXR = evalEdge(ryMid + colYShift(1.0f), xCWEndMid, slopeR, yMid, inliersR);
				outXL = outXR - float(effTotalCols) * 17.0f * anchorModW;
			}
		};

		auto tryDemodAndRS = [&](const std::vector<float>* cellDx, const std::vector<float>* cellDy) -> bool {
			std::vector<int> codewords(N, 0);
			std::vector<float> corrs(N, 0.0f);
			double sumCorr = 0.0;
			for (int r = 0; r < numRows; ++r) {
				const int cl = r % 3;
				const float ryMid = yRow0 + (r + 0.5f) * hRow;
				float xL = 0.0f, xR = 0.0f;
				evalRowEdges(ryMid, xL, xR);
				const float cellW = (xR - xL) / float(effTotalCols);
				const float mCell = cellW / 17.0f;
				if (mCell < 0.85f || mCell > 9.5f)
					continue;

				for (int c = 0; c < numDataCols; ++c) {
					const int idx = r * numDataCols + c;
					const float colFrac = (float(c + 1) + 0.5f) / float(effTotalCols);
					const float ys = colYShift(colFrac) + (cellDy ? (*cellDy)[idx] : 0.0f);
					const float ya = yRow0 + r * hRow + ys + 0.16f * hRow;
					const float yb = yRow0 + (r + 1) * hRow + ys - 0.16f * hRow;
					const float baseX = xL + float(c + 1) * cellW + (cellDx ? (*cellDx)[idx] : 0.0f);

					float v17[17], v34[34];
					int bestCw = 0;
					float bestC = -2.0f;
					float bestDx = 0.0f;
					if (sampleCell(baseX, mCell, ya, yb, v17, v34))
						bestC = matchCluster(v17, v34, cl, bestCw);
					// Local sub-pixel X alignment only on weaker cells (keeps easy cells fast!)
					if (bestC < 0.88f) {
						for (float dFrac : {-0.32f, 0.32f}) {
							if (sampleCell(baseX + dFrac * mCell, mCell, ya, yb, v17, v34)) {
								int cw = 0;
								float sc = matchCluster(v17, v34, cl, cw);
								if (sc > bestC) {
									bestC = sc;
									bestCw = cw;
									bestDx = dFrac * mCell;
								}
							}
						}
					}
					// Local sub-pixel Y alignment on still-weak cells (handles residual warp/shear curvature)
					if (bestC < 0.78f) {
						for (float dyFrac : {-0.22f, 0.22f}) {
							const float dy = dyFrac * hRow;
							if (sampleCell(baseX + bestDx, mCell, ya + dy, yb + dy, v17, v34)) {
								int cw = 0;
								float sc = matchCluster(v17, v34, cl, cw);
								if (sc > bestC) {
									bestC = sc;
									bestCw = cw;
								}
							}
						}
					}
					codewords[idx] = bestCw;
					corrs[idx] = std::max(0.0f, bestC);
					sumCorr += corrs[idx];
				}
			}
			if (sumCorr / float(N) < 0.50)
				return false;

			std::vector<int> order(N);
			for (int i = 0; i < N; ++i) order[i] = i;
			std::sort(order.begin(), order.end(), [&](int a, int b) { return corrs[a] < corrs[b]; });

			int cnt55 = 0, cnt65 = 0, cnt72 = 0, cnt80 = 0;
			for (int i = 0; i < N; ++i) {
				if (corrs[i] < 0.55f) ++cnt55;
				if (corrs[i] < 0.65f) ++cnt65;
				if (corrs[i] < 0.72f) ++cnt72;
				if (corrs[i] < 0.80f) ++cnt80;
			}
			const int minUnused = std::max(2, (numECC + 6) / 7);
			const int maxErase = std::max(0, numECC - minUnused);
			const int rawTryE[8] = {cnt55, cnt65, cnt72, cnt80, numECC / 2, (numECC * 3) / 4, (numECC * 7) / 8, 0};
			std::vector<int> tryE;
			for (int e : rawTryE) {
				int ce = std::clamp(e, 0, maxErase);
				if (std::find(tryE.begin(), tryE.end(), ce) == tryE.end())
					tryE.push_back(ce);
			}

			for (int nErase : tryE) {
				std::vector<int> cw = codewords;
				std::vector<int> erasures(order.begin(), order.begin() + nErase);
				std::sort(erasures.begin(), erasures.end());
				auto uec = ReedSolomonDecode(RSField::PDF417, cw, numECC, erasures);
				// Strict UEC guard (>= 0.15 AND >= 2 unused parity codewords -> < 1/863,041 RS false-accept) + exact SLD check!
				if (!uec || *uec < 0.15 || (*uec * numECC) < 1.99)
					continue;
				if (cw[0] < 1 || cw[0] + numECC != N)
					continue;
				auto dr = Pdf417::Decode(cw);
				if (dr.error() || dr.content().bytes.empty())
					continue;
				dr.setEcLevel(std::to_string(numECC * 100 / N) + "%");
				dr.addExtra(BarcodeExtra::UEC, *uec, -1.0);
				const float mOut = (anchorMode == 0) ? modW : anchorModW;
				auto getXL = [&](float y) {
					if (anchorMode == 2)
						return evalEdge(y, xCWEndMid, slopeR, yMid, inliersR) - float(effTotalCols) * 17.0f * mOut;
					return evalEdge(y, xCWStartMid, slopeL, yMid, inliersL);
				};
				auto getXR = [&](float y) {
					if (anchorMode == 1)
						return evalEdge(y, xCWStartMid, slopeL, yMid, inliersL) + float(effTotalCols) * 17.0f * mOut;
					return evalEdge(y, xCWEndMid, slopeR, yMid, inliersR);
				};
				int yT = std::clamp(static_cast<int>(std::lround(yRow0)), 0, h - 1);
				int yB = std::clamp(static_cast<int>(std::lround(yRow0 + numRows * hRow)), 0, h - 1);
				int xTL = std::clamp(static_cast<int>(std::lround(getXL(float(yT)) - 17.0f * mOut)), 0, w - 1);
				int xTR = std::clamp(static_cast<int>(std::lround(getXR(float(yT)) + 18.0f * mOut)), 0, w - 1);
				int xBL = std::clamp(static_cast<int>(std::lround(getXL(float(yB)) - 17.0f * mOut)), 0, w - 1);
				int xBR = std::clamp(static_cast<int>(std::lround(getXR(float(yB)) + 18.0f * mOut)), 0, w - 1);
				Position pos{PointI{xTL, yT}, PointI{xTR, yT}, PointI{xBR, yB}, PointI{xBL, yB}};
				outData = MatrixBarcode(std::move(dr), DetectorResult(BitMatrix{}, std::move(pos)), BarcodeFormat::PDF417);
				return true;
			}
			return false;
		};

		// Pass A: fast unwarped (linear shear only) decode
		if (tryDemodAndRS(nullptr, nullptr))
			return true;

		// Pass B: Chained per-(band, column) 2D warp tracker (recovers wave-warped & single-edge-anchored PDF417!)
		{
			const int nBands = (numRows >= 18) ? 3 : ((numRows >= 10) ? 2 : 1);
			std::vector<float> bandCenterR(nBands, 0.0f);
			std::vector<std::vector<float>> bandDx(nBands, std::vector<float>(numDataCols, 0.0f));
			std::vector<std::vector<float>> bandDy(nBands, std::vector<float>(numDataCols, 0.0f));

			for (int b = 0; b < nBands; ++b) {
				const int r0 = (b * numRows) / nBands;
				const int r1 = ((b + 1) * numRows) / nBands;
				bandCenterR[b] = 0.5f * float(r0 + r1 - 1);
				std::vector<int> sampleRows;
				const int spanR = std::max(1, r1 - r0);
				const int nSamp = std::min(4, spanR);
				for (int s = 0; s < nSamp; ++s)
					sampleRows.push_back(r0 + ((2 * s + 1) * spanR) / (2 * nSamp));

				auto scoreColOffset = [&](int c, float dxPx, float dyPx) -> float {
					const float colFrac = (float(c + 1) + 0.5f) / float(effTotalCols);
					const float baseYs = colYShift(colFrac) + dyPx;
					float scSum = 0.0f;
					int scCnt = 0;
					for (int r : sampleRows) {
						const float ryMid = yRow0 + (r + 0.5f) * hRow;
						float xL = 0.0f, xR = 0.0f;
						evalRowEdges(ryMid, xL, xR);
						const float cellW = (xR - xL) / float(effTotalCols);
						const float mCell = cellW / 17.0f;
						if (mCell < 0.85f || mCell > 9.5f)
							continue;
						const float ya = yRow0 + r * hRow + baseYs + 0.16f * hRow;
						const float yb = yRow0 + (r + 1) * hRow + baseYs - 0.16f * hRow;
						const float baseX = xL + float(c + 1) * cellW + dxPx;
						float v17[17], v34[34];
						if (sampleCell(baseX, mCell, ya, yb, v17, v34)) {
							scSum += matchCluster17(v17, r % 3);
							++scCnt;
						}
					}
					return (scCnt > 0) ? (scSum / float(scCnt)) : -2.0f;
				};

				const float mRef = (anchorMode == 0) ? modW : anchorModW;
				float curDx = 0.0f, curDy = 0.0f;
				const bool fromRight = (anchorMode == 2) || (anchorMode == 0 && bestStopCorr > bestStartCorr + 0.04f);
				const int cStart = fromRight ? (numDataCols - 1) : 0;
				const int cStep = fromRight ? -1 : 1;
				for (int ci = 0; ci < numDataCols; ++ci) {
					const int c = cStart + ci * cStep;
					// 1) Coarse X search (+/- 2.0 mod on first col, +/- 1.25 mod around chained curDx thereafter)
					float bestDx = curDx, bestDy = curDy;
					float bestSc = scoreColOffset(c, curDx, curDy);
					const int xRad = (ci == 0) ? 8 : 5;
					for (int ix = -xRad; ix <= xRad; ++ix) {
						if (ix == 0) continue;
						const float tx = curDx + ix * 0.25f * mRef;
						float sc = scoreColOffset(c, tx, curDy);
						if (sc > bestSc) { bestSc = sc; bestDx = tx; }
					}
					// 2) Y search (+/- 0.75 rows around chained curDy, clamped to +/- 1.5 rows)
					for (int iy = -5; iy <= 5; ++iy) {
						if (iy == 0) continue;
						const float ty = std::clamp(curDy + iy * 0.15f * hRow, -1.5f * hRow, 1.5f * hRow);
						float sc = scoreColOffset(c, bestDx, ty);
						if (sc > bestSc) { bestSc = sc; bestDy = ty; }
					}
					// 3) Fine X polish (+/- 0.20 modules)
					const float midDx = bestDx;
					for (int ix : {-2, -1, 1, 2}) {
						const float tx = midDx + ix * 0.10f * mRef;
						float sc = scoreColOffset(c, tx, bestDy);
						if (sc > bestSc) { bestSc = sc; bestDx = tx; }
					}
					// Only update chained state if this column had a genuine clean lock (prevents pen/stamp hijacking!)
					if (bestSc >= 0.74f) {
						curDx = bestDx;
						curDy = bestDy;
					}
					bandDx[b][c] = curDx;
					bandDy[b][c] = curDy;
				}
			}

			// Vertically interpolate (bandDx, bandDy) smoothly to every row r
			std::vector<float> cellDx(N, 0.0f), cellDy(N, 0.0f);
			for (int r = 0; r < numRows; ++r) {
				for (int c = 0; c < numDataCols; ++c) {
					float dx = bandDx[0][c], dy = bandDy[0][c];
					if (nBands > 1) {
						if (float(r) <= bandCenterR.front()) {
							dx = bandDx.front()[c];
							dy = bandDy.front()[c];
						} else if (float(r) >= bandCenterR.back()) {
							dx = bandDx.back()[c];
							dy = bandDy.back()[c];
						} else {
							for (int b = 0; b + 1 < nBands; ++b) {
								if (float(r) >= bandCenterR[b] && float(r) <= bandCenterR[b + 1]) {
									float t = (float(r) - bandCenterR[b]) / std::max(1e-3f, bandCenterR[b + 1] - bandCenterR[b]);
									dx = bandDx[b][c] + t * (bandDx[b + 1][c] - bandDx[b][c]);
									dy = bandDy[b][c] + t * (bandDy[b + 1][c] - bandDy[b][c]);
									break;
								}
							}
						}
					}
					cellDx[r * numDataCols + c] = dx;
					cellDy[r * numDataCols + c] = dy;
				}
			}
			if (tryDemodAndRS(&cellDx, &cellDy))
				return true;
		}
	}
	return false;
}

static Barcodes DecodePDF417MatchedFilterROI(const ImageView& src)
{
	static const PDF417PSFTemplates tpl;
	BarcodeData bd;
	bool strongRightSideUp = false, sawWideBar = false;
	if (DecodePDF417MatchedFilterOneDir(src, tpl, bd, strongRightSideUp, sawWideBar)) {
		Barcodes out;
		out.emplace_back(std::move(bd));
		return out;
	}
	// Also check 180-deg upside-down PDF417 only when 0-deg did NOT already lock right-side-up indicators AND saw wide bars
	const int w = src.width(), h = src.height();
	if (!strongRightSideUp && sawWideBar && w >= 110 && h >= 24 && w <= h * 16 && w * h <= 600000) {
		Image rot(w, h, ImageFormat::Lum);
		auto* dst = const_cast<uint8_t*>(rot.data());
		for (int y = 0; y < h; ++y) {
			const uint8_t* r = src.data(0, h - 1 - y);
			uint8_t* o = dst + static_cast<size_t>(y) * w;
			for (int x = 0; x < w; ++x)
				o[x] = r[w - 1 - x];
		}
		bool dummy1 = false, dummy2 = false;
		if (DecodePDF417MatchedFilterOneDir(rot, tpl, bd, dummy1, dummy2)) {
			for (int i = 0; i < 4; ++i)
				bd.position[i] = {w - 1 - bd.position[i].x, h - 1 - bd.position[i].y};
			Barcodes out;
			out.emplace_back(std::move(bd));
			return out;
		}
	}
	return {};
}
#endif

static inline int PopCount16(uint16_t m)
{
	int c = 0;
	while (m) {
		m &= uint16_t(m - 1);
		++c;
	}
	return c;
}

static inline bool IsLinearFormat(BarcodeFormat f)
{
	return (f & BarcodeFormat::AllLinear);
}

static bool IsStrongRSBarcode(const Barcode& b)
{
	const auto f = b.format();
	if (f == BarcodeFormat::PDF417) {
		auto uec = b.extra("UEC");
		return uec.empty() || std::strtof(uec.c_str(), nullptr) >= 0.15f;
	}
	return (f & (BarcodeFormat::QRCode | BarcodeFormat::DataMatrix | BarcodeFormat::Aztec | BarcodeFormat::MaxiCode |
				 BarcodeFormat::MicroPDF417 | BarcodeFormat::CompactPDF417));
}

// Split an anisotropic non-stacked ROI crop vertically when it contains 2+ distinct stacked barcode bands
// separated by a horizontal white quiet-zone gap (e.g. stacked labels 8-30 px apart tilted 20-35 deg).
static std::vector<ROICandidate> SplitStackedBands(const ImageView& crop, const ROICandidate& roi)
{
	const int w = crop.width(), h = crop.height();
	if (w < 48 || h < 36)
		return {};

	std::vector<float> rowG(h, 0.0f);
	float maxRowG = 0.0f;
	for (int y = 0; y < h; ++y) {
		const uint8_t* r = crop.data(0, y);
		int64_t g = 0;
		for (int x = 1; x < w - 1; ++x)
			g += std::abs(int(r[x + 1]) - int(r[x - 1]));
		rowG[y] = float(g) / float(w);
		if (rowG[y] > maxRowG)
			maxRowG = rowG[y];
	}
	if (maxRowG < 6.0f)
		return {};

	const float hiThr = maxRowG * 0.30f;
	const float loThr = maxRowG * 0.22f;
	struct Band { int s, e; float peak; };
	std::vector<Band> bands;
	int curS = -1, gap = 0;
	float curPeak = 0.0f;
	for (int y = 0; y < h; ++y) {
		if (rowG[y] >= (curS < 0 ? hiThr : loThr)) {
			if (curS < 0) {
				curS = y;
				curPeak = rowG[y];
			} else {
				curPeak = std::max(curPeak, rowG[y]);
			}
			gap = 0;
		} else if (curS >= 0) {
			++gap;
			if (gap >= 4) {
				int endY = y - gap + 1;
				if (endY - curS >= 10 && curPeak >= maxRowG * 0.40f)
					bands.push_back({curS, endY, curPeak});
				curS = -1;
				gap = 0;
				curPeak = 0.0f;
			}
		}
	}
	if (curS >= 0) {
		int endY = h - gap;
		if (endY - curS >= 10 && curPeak >= maxRowG * 0.40f)
			bands.push_back({curS, endY, curPeak});
	}

	if (bands.size() < 2)
		return {};

	const float ca = std::cos(roi.angleRad);
	const float sa = std::sin(roi.angleRad);
	const float halfH = h * 0.5f;
	std::vector<ROICandidate> subRois;
	subRois.reserve(bands.size());
	for (const auto& b : bands) {
		const float bandH = float(b.e - b.s);
		const float midV = 0.5f * (b.s + b.e) - halfH;
		ROICandidate sub = roi;
		sub.cx = roi.cx - midV * sa;
		sub.cy = roi.cy + midV * ca;
		sub.coreHalfV = bandH * 0.5f;
		// Keep padding tight enough not to swallow the neighboring label when gap is 8-12 px
		const float padV = std::clamp(bandH * 0.25f, 8.0f, 20.0f);
		sub.halfV = bandH * 0.5f + padV;
		subRois.push_back(sub);
	}
	return subRois;
}

} // namespace

bool BarcodesAtSameLocation(const Position& a, const Position& b)
{
	auto quadFrame = [](const Position& p, float& ux, float& uy, float& lenU, float& thickV) -> bool {
		float dx = float(p[1].x - p[0].x);
		float dy = float(p[1].y - p[0].y);
		lenU = std::hypot(dx, dy);
		if (lenU < 1e-3f) {
			dx = float(p[2].x - p[3].x);
			dy = float(p[2].y - p[3].y);
			lenU = std::hypot(dx, dy);
		}
		if (lenU < 1e-3f)
			return false;
		ux = dx / lenU;
		uy = dy / lenU;
		const float vx = -uy, vy = ux;
		float minV = 1e9f, maxV = -1e9f;
		for (int i = 0; i < 4; ++i) {
			float v = p[i].x * vx + p[i].y * vy;
			minV = std::min(minV, v);
			maxV = std::max(maxV, v);
		}
		thickV = maxV - minV;
		return true;
	};

	float uxA = 1, uyA = 0, lenA = 0, thickA = 0;
	float uxB = 1, uyB = 0, lenB = 0, thickB = 0;
	if (!quadFrame(a, uxA, uyA, lenA, thickA) || !quadFrame(b, uxB, uyB, lenB, thickB))
		return HaveIntersectingBoundingBoxes(a, b);

	auto project = [](const Position& p, float ax, float ay, float& lo, float& hi) {
		lo = 1e9f;
		hi = -1e9f;
		for (int i = 0; i < 4; ++i) {
			float d = p[i].x * ax + p[i].y * ay;
			lo = std::min(lo, d);
			hi = std::max(hi, d);
		}
	};

	// 1. Separating Axis Theorem (SAT) on oriented quads (inflating degenerate 0-height 1D lines by 1.5 px)
	const float axes[4][2] = {{uxA, uyA}, {-uyA, uxA}, {uxB, uyB}, {-uyB, uxB}};
	bool satIntersect = true;
	for (const auto& ax : axes) {
		float loA, hiA, loB, hiB;
		project(a, ax[0], ax[1], loA, hiA);
		project(b, ax[0], ax[1], loB, hiB);
		if (hiA - loA < 3.0f) {
			loA -= 1.5f;
			hiA += 1.5f;
		}
		if (hiB - loB < 3.0f) {
			loB -= 1.5f;
			hiB += 1.5f;
		}
		if (hiA < loB || hiB < loA) {
			satIntersect = false;
			break;
		}
	}
	if (satIntersect)
		return true;

	// 2. Two thin parallel 1D strips from nearby scanlines of the SAME barcode (strictly < 8 px gap so stacked labels stay distinct!)
	if (thickA <= 30.0f && thickB <= 30.0f && std::abs(uxA * uyB - uyA * uxB) < 0.22f) {
		float loUA, hiUA, loUB, hiUB;
		project(a, uxA, uyA, loUA, hiUA);
		project(b, uxA, uyA, loUB, hiUB);
		const float overlapU = std::min(hiUA, hiUB) - std::max(loUA, loUB);
		const float minLenU = std::max(1.0f, std::min(hiUA - loUA, hiUB - loUB));
		if (overlapU >= 0.50f * minLenU) {
			float loVA, hiVA, loVB, hiVB;
			project(a, -uyA, uxA, loVA, hiVA);
			project(b, -uyA, uxA, loVB, hiVB);
			const float gapV = std::max(0.0f, std::max(loVA - hiVB, loVB - hiVA));
			if (gapV <= 4.0f)
				return true;
		}
	}
	return false;
}

void ResolveLocationConflicts(Barcodes& list)
{
	const size_t n = list.size();
	if (n < 2)
		return;

	auto clearlyBeats = [](const Barcode& strong, const Barcode& weak) -> bool {
		if (bool(strong.error()) != bool(weak.error()))
			return !strong.error();
		if (IsStrongRSBarcode(strong) && IsLinearFormat(weak.format()) && weak.d->passCount <= 1 && weak.d->lineCount <= 4)
			return true;
		if (IsLinearFormat(strong.format()) && IsLinearFormat(weak.format())) {
			if (strong.d->passCount >= 3 && strong.d->passCount >= weak.d->passCount + 2 &&
				strong.d->lineCount >= weak.d->lineCount)
				return true;
			if (strong.d->lineCount >= std::max(8, weak.d->lineCount * 3) && strong.d->passCount >= weak.d->passCount)
				return true;
		}
		return false;
	};

	std::vector<uint8_t> drop(n, 0);
	for (size_t i = 0; i < n; ++i) {
		for (size_t j = i + 1; j < n; ++j) {
			if (!BarcodesAtSameLocation(list[i].position(), list[j].position()))
				continue;

			const auto& a = list[i];
			const auto& b = list[j];
			if (a.format() == b.format() && a.bytes() == b.bytes() && a.error() == b.error()) {
				// Agreeing duplicate: keep the stronger one and merge evidence counts
				if (!drop[i] && !drop[j]) {
					const bool aBetter = (a.d->passCount > b.d->passCount) ||
										 (a.d->passCount == b.d->passCount && a.d->lineCount >= b.d->lineCount);
					if (aBetter) {
						list[i].d->passCount = std::max(a.d->passCount, b.d->passCount);
						list[i].d->lineCount = std::max(a.d->lineCount, b.d->lineCount);
						drop[j] = 1;
					} else {
						list[j].d->passCount = std::max(a.d->passCount, b.d->passCount);
						list[j].d->lineCount = std::max(a.d->lineCount, b.d->lineCount);
						drop[i] = 1;
					}
				}
				continue;
			}

			// Different texts at the same physical location: conflict!
			if (clearlyBeats(a, b)) {
				drop[j] = 1;
			} else if (clearlyBeats(b, a)) {
				drop[i] = 1;
			} else {
				drop[i] = 1;
				drop[j] = 1;
			}
		}
	}

	Barcodes kept;
	kept.reserve(n);
	for (size_t i = 0; i < n; ++i) {
		if (!drop[i])
			kept.push_back(std::move(list[i]));
	}
	list = std::move(kept);
}

Barcodes DetectAndReadDeskewedROIs(const ImageView& lumIv, const ReaderOptions& opts,
								   const MultiFormatReader& /*fullReader*/, const Barcodes& existing,
								   int maxAdditionalSymbols)
{
	if (maxAdditionalSymbols <= 0)
		return {};

	auto rois = FindBarcodeROIs(lumIv, existing);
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

	const uint8_t roiMaxSymbols = static_cast<uint8_t>(std::clamp(maxAdditionalSymbols, 1, 8));
	const uint8_t baseMinLines = std::max<uint8_t>(1, opts.minLineCount());
	const uint8_t up2xMinLines = static_cast<uint8_t>(std::min<int>(255, int(std::max<uint8_t>(2, baseMinLines)) * 2));

	ReaderOptions anisoOpts = opts;
	anisoOpts.formats(effAnisoFormats).tryDownscale(false).tryRotate(false).maxNumberOfSymbols(roiMaxSymbols);
	std::unique_ptr<MultiFormatReader> anisoReader;
	if (!effAnisoFormats.empty())
		anisoReader = std::make_unique<MultiFormatReader>(anisoOpts);

	ReaderOptions anisoFastOpts = anisoOpts;
	anisoFastOpts.tryHarder(false);
	std::unique_ptr<MultiFormatReader> anisoFastReader;
	if (!effAnisoFormats.empty())
		anisoFastReader = std::make_unique<MultiFormatReader>(anisoFastOpts);

	ReaderOptions linearFastOpts = opts;
	linearFastOpts.formats(effLinearFormats).tryDownscale(false).tryRotate(false).tryHarder(false).maxNumberOfSymbols(roiMaxSymbols);
	std::unique_ptr<MultiFormatReader> linearFastReader;
	if (!effLinearFormats.empty())
		linearFastReader = std::make_unique<MultiFormatReader>(linearFastOpts);

	// 2x-upscaled readers require 2x lineCount so we count distinct SOURCE rows!
	ReaderOptions upAnisoOpts = anisoOpts;
	upAnisoOpts.minLineCount(up2xMinLines);
	std::unique_ptr<MultiFormatReader> upAnisoReader;
	if (!effAnisoFormats.empty())
		upAnisoReader = std::make_unique<MultiFormatReader>(upAnisoOpts);

	ReaderOptions upLinearFastOpts = linearFastOpts;
	upLinearFastOpts.minLineCount(up2xMinLines);
	std::unique_ptr<MultiFormatReader> upLinearFastReader;
	if (!effLinearFormats.empty())
		upLinearFastReader = std::make_unique<MultiFormatReader>(upLinearFastOpts);

	ReaderOptions stackedOpts = opts;
	stackedOpts.formats(effStackedFormats).tryDownscale(false).tryRotate(false).maxNumberOfSymbols(roiMaxSymbols);
	std::unique_ptr<MultiFormatReader> stackedReader;
	if (!effStackedFormats.empty())
		stackedReader = std::make_unique<MultiFormatReader>(stackedOpts);

	ReaderOptions isoOpts = opts;
	isoOpts.formats(effIsoFormats).tryDownscale(false).maxNumberOfSymbols(roiMaxSymbols);
	std::unique_ptr<MultiFormatReader> isoReader;
	if (!effIsoFormats.empty())
		isoReader = std::make_unique<MultiFormatReader>(isoOpts);

	// Fast 2D reader for secondary fallback passes (Pass 2b/4/5): skips redundant maxError=1 + 2-FP QR retries
	ReaderOptions isoFastOpts = opts;
	isoFastOpts.formats(effIsoFormats).tryDownscale(true).maxNumberOfSymbols(roiMaxSymbols);
	std::unique_ptr<MultiFormatReader> isoFastReader;
	if (!effIsoFormats.empty())
		isoFastReader = std::make_unique<MultiFormatReader>(isoFastOpts);

	ReaderOptions dmOpts = opts;
	dmOpts.formats(BarcodeFormat::DataMatrix).tryDownscale(false).maxNumberOfSymbols(roiMaxSymbols);
	std::unique_ptr<MultiFormatReader> dmOnlyReader;
	if (opts.hasAnyFormat(BarcodeFormat::DataMatrix))
		dmOnlyReader = std::make_unique<MultiFormatReader>(dmOpts);

	enum class PassFamily : uint8_t
	{
		GlobalHist = 0, // HybridBinarizer & GlobalHistogramBinarizer share identical 1D getPatternRow()!
		LocalAdapt = 1,
		Despeckle = 2,
		Dewarp = 3,
		Composite = 4,
		Unsharp = 5,
		Upscale2x = 6,
		MatchedFilter = 7,
		Downscale2x = 8,
	};

	struct LinearVote
	{
		Barcode best;
		uint16_t familyMask = 0;
		int maxLineCount = 0;
		int mfBands = 0;
	};
	struct LinearCluster
	{
		Position anchor;
		float roiMinX = 0, roiMaxX = 0;
		float roiMinY = 0, roiMaxY = 0;
		std::vector<LinearVote> votes;
	};

	Barcodes found;
	int remaining = maxAdditionalSymbols;

	auto pushAccepted = [&](Barcode&& r, const ROICandidate& roi) -> bool {
		if (remaining <= 0)
			return false;
		if (!IsDuplicateInList(existing, r, roi) && !IsDuplicateInList(found, r, roi)) {
			r.setReaderOptions(opts);
			found.push_back(std::move(r));
			--remaining;
			return true;
		}
		return false;
	};

	auto decodeOnePolarity = [&](ROICandidate roi, Image& crop, int roiW, int roiH, uint8_t borderLum,
								 bool inverted, const MultiFormatReader* primaryReader) -> bool {
		if (remaining <= 0)
			return false;

		Image invBuf;
		ImageView workCrop = crop;
		if (inverted) {
			invBuf = InvertGrayROI(crop);
			workCrop = invBuf;
		}

		// For thin 1D ROIs (roiH <= 140), use pure linearFastReader in fallback passes so PDF417 never triggers
		// a full-ROI 2D Sauvola integral image (getBlackMatrix) on thin 1D/text strips!
		const MultiFormatReader* fastAniso =
			roi.isStacked ? nullptr : ((roiH <= 140 && linearFastReader) ? linearFastReader.get() : anisoFastReader.get());
		const MultiFormatReader* upFastAniso =
			roi.isStacked ? nullptr : ((roiH <= 140 && upLinearFastReader) ? upLinearFastReader.get() : upAnisoReader.get());

		// Precompute per-row horizontal gradient once so we can tell if two 1D scanlines inside this crop
		// belong to the SAME barcode band (no >= 4 px white gap between them) vs two separate stacked labels!
		std::vector<float> cropRowG(roiH, 0.0f);
		float cropMaxRowG = 0.0f;
		auto recomputeCropRowG = [&]() {
			cropRowG.assign(roiH, 0.0f);
			cropMaxRowG = 0.0f;
			for (int y = 0; y < roiH; ++y) {
				const uint8_t* r = workCrop.data(0, y);
				int64_t g = 0;
				for (int x = 1; x < roiW - 1; ++x)
					g += std::abs(int(r[x + 1]) - int(r[x - 1]));
				cropRowG[y] = float(g) / float(std::max(1, roiW));
				if (cropRowG[y] > cropMaxRowG)
					cropMaxRowG = cropRowG[y];
			}
		};
		if (roi.isAnisotropic && !roi.isStacked)
			recomputeCropRowG();

		auto sameCropBand = [&](float minXA, float maxXA, float minYA, float maxYA,
								float minXB, float maxXB, float minYB, float maxYB) -> bool {
			const float ovX = std::min(maxXA, maxXB) - std::max(minXA, minXB);
			const float minSpanX = std::max(1.0f, std::min(maxXA - minXA, maxXB - minXB));
			if (ovX < 0.50f * minSpanX)
				return false;
			if (maxYA >= minYB - 2.0f && maxYB >= minYA - 2.0f)
				return true;
			const int gapStart = std::clamp(static_cast<int>(std::floor(std::min(maxYA, maxYB))) + 1, 0, roiH - 1);
			const int gapEnd = std::clamp(static_cast<int>(std::ceil(std::max(minYA, minYB))) - 1, 0, roiH - 1);
			if (gapEnd - gapStart + 1 < 4)
				return true;
			if (cropMaxRowG < 4.0f)
				return false;
			const float lowThr = cropMaxRowG * 0.22f;
			int whiteStreak = 0;
			for (int y = gapStart; y <= gapEnd; ++y) {
				if (cropRowG[y] < lowThr) {
					if (++whiteStreak >= 4)
						return false; // real white quiet-zone gap between two stacked labels!
				} else {
					whiteStreak = 0;
				}
			}
			return true;
		};

		std::vector<LinearCluster> linearClusters;
		bool addedNonLinear = false;
		const int reqLinearPasses = 2;
		const int reqMfBands = std::max<int>(2, baseMinLines);

		auto recordResults = [&](Barcodes&& rs, PassFamily family, float scaleFromRoi = 1.0f,
								 int compY0 = -1, int compY1 = -1) -> bool {
			bool anyNonLinear = false;
			for (auto& r : rs) {
				// Guard against Reed-Solomon miscorrection on warped/sheared PDF417 ROI fallbacks when 100% of EC capacity is exhausted (UEC == 0.00)
				if (r.format() == BarcodeFormat::PDF417) {
					auto uec = r.extra("UEC");
					if (!uec.empty() && std::strtof(uec.c_str(), nullptr) <= 0.001f)
						continue;
				}

				const bool isLin = IsLinearFormat(r.format());
				// After 2x upscaling, enforce distinct SOURCE row span and normalize lineCount back to source rows
				if (isLin && scaleFromRoi > 1.5f) {
					const auto& p = r.position();
					const int spanY = std::max(std::abs(p[2].y - p[0].y), std::abs(p[3].y - p[1].y));
					const int minSrcRows = std::max<int>(2, baseMinLines);
					if (r.d->lineCount < minSrcRows * 2 || spanY < (minSrcRows - 1) * 2)
						continue;
					r.d->lineCount = std::max(1, r.d->lineCount / 2);
				}

				// Fix composite strip Y coordinates (0..2) back to actual active barcode band [compY0, compY1] in workCrop
				if (compY0 >= 0 && compY1 > compY0) {
					auto& p = r.d->position;
					const bool rev = p[0].x > p[1].x;
					if (!rev) {
						p[0].y = compY0;
						p[1].y = compY0;
						p[2].y = compY1;
						p[3].y = compY1;
					} else {
						p[0].y = compY1;
						p[1].y = compY1;
						p[2].y = compY0;
						p[3].y = compY0;
					}
				}

				float rMinX = 1e9f, rMaxX = -1e9f, rMinY = 1e9f, rMaxY = -1e9f;
				for (int i = 0; i < 4; ++i) {
					const float rx = r.position()[i].x / scaleFromRoi;
					const float ry = r.position()[i].y / scaleFromRoi;
					rMinX = std::min(rMinX, rx);
					rMaxX = std::max(rMaxX, rx);
					rMinY = std::min(rMinY, ry);
					rMaxY = std::max(rMaxY, ry);
				}

				r.d->position = MapPositionToFullImage(r.position(), roi, roiW, roiH, scaleFromRoi);
				r.d->isInverted = inverted;

				if (!isLin) {
					if (pushAccepted(std::move(r), roi)) {
						addedNonLinear = true;
						anyNonLinear = true;
					}
					continue;
				}

				// Record linear vote into its physical location cluster
				const uint16_t famBit = static_cast<uint16_t>(1u << static_cast<uint8_t>(family));
				LinearCluster* targetCluster = nullptr;
				for (auto& cl : linearClusters) {
					if (BarcodesAtSameLocation(cl.anchor, r.position()) ||
						sameCropBand(cl.roiMinX, cl.roiMaxX, cl.roiMinY, cl.roiMaxY, rMinX, rMaxX, rMinY, rMaxY)) {
						targetCluster = &cl;
						cl.roiMinX = std::min(cl.roiMinX, rMinX);
						cl.roiMaxX = std::max(cl.roiMaxX, rMaxX);
						cl.roiMinY = std::min(cl.roiMinY, rMinY);
						cl.roiMaxY = std::max(cl.roiMaxY, rMaxY);
						break;
					}
				}
				if (!targetCluster) {
					linearClusters.push_back({r.position(), rMinX, rMaxX, rMinY, rMaxY, {}});
					targetCluster = &linearClusters.back();
				}

				LinearVote* targetVote = nullptr;
				for (auto& v : targetCluster->votes) {
					if (v.best.format() == r.format() && v.best.bytes() == r.bytes() && v.best.error() == r.error()) {
						targetVote = &v;
						break;
					}
				}
				if (!targetVote) {
					LinearVote v;
					v.familyMask = famBit;
					v.maxLineCount = r.d->lineCount;
					if (family == PassFamily::MatchedFilter)
						v.mfBands = r.d->lineCount;
					v.best = std::move(r);
					targetCluster->votes.push_back(std::move(v));
				} else {
					targetVote->familyMask |= famBit;
					if (family == PassFamily::MatchedFilter)
						targetVote->mfBands = std::max(targetVote->mfBands, r.d->lineCount);
					if (r.d->lineCount > targetVote->maxLineCount ||
						(compY0 < 0 && scaleFromRoi == 1.0f && r.d->lineCount >= targetVote->maxLineCount)) {
						targetVote->maxLineCount = std::max(targetVote->maxLineCount, r.d->lineCount);
						targetVote->best = std::move(r);
					}
				}
			}
			return anyNonLinear;
		};

		auto allLinearConfirmed = [&]() -> bool {
			if (linearClusters.empty())
				return false;
			for (const auto& cl : linearClusters) {
				if (cl.votes.size() != 1)
					return false;
				const auto& v = cl.votes.front();
				const int passes = PopCount16(v.familyMask);
				const bool mfOk = (v.familyMask & (1u << static_cast<uint8_t>(PassFamily::MatchedFilter))) &&
								  v.mfBands >= reqMfBands;
				if (passes < reqLinearPasses && !mfOk)
					return false;
			}
			return true;
		};

		auto tryWorkBitmap = [&](BinaryBitmap& bm, const MultiFormatReader& rdr, PassFamily family,
								 float scaleFromRoi = 1.0f, int compY0 = -1, int compY1 = -1) -> bool {
			const int maxInRoi = std::clamp(remaining, 1, 8);
			return recordResults(rdr.read(bm, maxInRoi), family, scaleFromRoi, compY0, compY1);
		};

		auto finalizeLinear = [&]() -> bool {
			bool anyAdded = false;
			for (auto& cl : linearClusters) {
				if (cl.votes.empty())
					continue;
				if (cl.votes.size() == 1) {
					auto& v = cl.votes.front();
					const int passes = PopCount16(v.familyMask);
					const bool mfOk = (v.familyMask & (1u << static_cast<uint8_t>(PassFamily::MatchedFilter))) &&
									  v.mfBands >= reqMfBands;
					if (passes >= reqLinearPasses || mfOk) {
						v.best.d->passCount = std::max(passes, mfOk ? v.mfBands : 0);
						v.best.d->lineCount = v.maxLineCount;
						if (pushAccepted(std::move(v.best), roi))
							anyAdded = true;
					}
				} else {
					// Conflict at the same location: different texts decoded by different passes.
					// Return NEITHER unless the top candidate has clearly stronger independent evidence!
					std::sort(cl.votes.begin(), cl.votes.end(), [](const LinearVote& a, const LinearVote& b) {
						const int pa = PopCount16(a.familyMask);
						const int pb = PopCount16(b.familyMask);
						if (pa != pb)
							return pa > pb;
						return a.maxLineCount > b.maxLineCount;
					});
					const int p0 = PopCount16(cl.votes[0].familyMask);
					const int p1 = PopCount16(cl.votes[1].familyMask);
					if (p0 >= 3 && p0 >= p1 + 2 && cl.votes[0].maxLineCount >= cl.votes[1].maxLineCount) {
						cl.votes[0].best.d->passCount = p0;
						cl.votes[0].best.d->lineCount = cl.votes[0].maxLineCount;
						if (pushAccepted(std::move(cl.votes[0].best), roi))
							anyAdded = true;
					}
				}
			}
			return anyAdded;
		};

		// Pass 1: Fast HybridBinarizer on tight deskewed ROI
		{
			HybridBinarizer bm(workCrop);
			if (roi.isAnisotropic && fastAniso)
				tryWorkBitmap(bm, *fastAniso, PassFamily::GlobalHist);
			if (linearClusters.empty() && !addedNonLinear)
				tryWorkBitmap(bm, *primaryReader, PassFamily::GlobalHist);
			if (addedNonLinear && linearClusters.empty())
				return true;
			if (!inverted && opts.tryInvert() && !roi.isAnisotropic && !addedNonLinear) {
				bm.invert();
				const int maxInRoi = std::clamp(remaining, 1, 8);
				auto invRs = primaryReader->read(bm, maxInRoi);
				for (auto& r : invRs) {
					if (r.format() == BarcodeFormat::PDF417) {
						auto uec = r.extra("UEC");
						if (!uec.empty() && std::strtof(uec.c_str(), nullptr) <= 0.001f)
							continue;
					}
					r.d->position = MapPositionToFullImage(r.position(), roi, roiW, roiH, 1.0f);
					r.d->isInverted = true;
					if (pushAccepted(std::move(r), roi))
						addedNonLinear = true;
				}
				if (addedNonLinear)
					return true;
			}
		}

		// Pass 1b: Fine projection-gradient angle lock (< 0.3 deg) only if Pass 1 found nothing yet
		if (roi.isAnisotropic && linearClusters.empty() && !addedNonLinear) {
			const float dAngle = EstimateResidualSkewRad(workCrop);
			if (dAngle != 0.0f) {
				roi.angleRad += dAngle;
				crop = WarpROI(lumIv, roi, roiW, roiH, borderLum);
				if (inverted) {
					invBuf = InvertGrayROI(crop);
					workCrop = invBuf;
				} else {
					workCrop = crop;
				}
				if (!roi.isStacked)
					recomputeCropRowG();
				HybridBinarizer bm(workCrop);
				if (fastAniso)
					tryWorkBitmap(bm, *fastAniso, PassFamily::GlobalHist);
				if (linearClusters.empty() && !addedNonLinear)
					tryWorkBitmap(bm, *primaryReader, PassFamily::GlobalHist);
				if (addedNonLinear && linearClusters.empty())
					return true;
			}
		}

		// Pass 2: GlobalHistogram (only differs from HybridBinarizer on 2D/PDF417 getBlackMatrix!) +
		// LocalAdaptiveROIBinarizer (genuinely independent 1D sliding-window binarizer -> confirms Pass 1 1D in ~0.2 ms!)
		{
			if (roi.isAnisotropic && (roi.isStacked || (roiH > 140 && stackedReader))) {
				GlobalHistogramBinarizer gbm(workCrop);
				const MultiFormatReader& gRdr = roi.isStacked ? *primaryReader : *stackedReader;
				tryWorkBitmap(gbm, gRdr, PassFamily::GlobalHist);
				if (addedNonLinear && linearClusters.empty())
					return true;
			}
			if (!roi.isStacked) {
				LocalAdaptiveROIBinarizer bm(workCrop, 0.2f, std::clamp(std::min(roiW, roiH) / 6, 8, 18));
				const MultiFormatReader& rdr2 = (roi.isAnisotropic && fastAniso) ? *fastAniso : *primaryReader;
				tryWorkBitmap(bm, rdr2, PassFamily::LocalAdapt);
				if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
			}
		}

		// Pass 2b: Zero-erosion isolated speckle removal + morphological close for 1-bit scanned PDFs
		if (!roi.isStacked) {
			const MultiFormatReader& rdr2b = (!roi.isAnisotropic && isoFastReader) ? *isoFastReader : *primaryReader;
			int fixedCount = 0;
			if (Image clean = DespeckleROI(workCrop, fixedCount); fixedCount >= 2 && clean.data()) {
				HybridBinarizer bm(clean);
				tryWorkBitmap(bm, rdr2b, PassFamily::Despeckle);
				if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
				if (!roi.isAnisotropic) {
					bm.close();
					if (tryWorkBitmap(bm, rdr2b, PassFamily::Despeckle)) {
						finalizeLinear();
						return true;
					}
				}
			} else if (!roi.isAnisotropic) {
				HybridBinarizer bm(workCrop);
				bm.close();
				if (tryWorkBitmap(bm, rdr2b, PassFamily::Despeckle)) {
					finalizeLinear();
					return true;
				}
			}
		}

		// Pass 3: For anisotropic (1D/PDF417) ROIs, try vertical-wave dewarp & (for 1D) sharpness composite
		// Note: Dewarp only shifts rows vertically (same horizontal bar widths), so Hybrid & LocalAdapt on dewarped
		// tag as GlobalHist & LocalAdapt respectively (a genuinely dewarped 1D code passes BOTH binarizers!).
		if (roi.isAnisotropic && !roi.isStacked) {
			if (Image dewarped = DewarpVerticalWaveROI(workCrop); dewarped.data()) {
				HybridBinarizer bm1(dewarped);
				tryWorkBitmap(bm1, *primaryReader, PassFamily::GlobalHist);
				if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
				if (fastAniso) {
					LocalAdaptiveROIBinarizer bm2(dewarped);
					tryWorkBitmap(bm2, *fastAniso, PassFamily::LocalAdapt);
					if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
						finalizeLinear();
						return true;
					}
				}
			}

			if (fastAniso) {
				int compY0 = 0, compY1 = 0;
				if (Image comp = SharpnessComposite1DROI(workCrop, compY0, compY1, false); comp.data()) {
					LocalAdaptiveROIBinarizer bm(comp);
					tryWorkBitmap(bm, *fastAniso, PassFamily::Composite, 1.0f, compY0, compY1);
					if (!allLinearConfirmed()) {
						HybridBinarizer bm2(comp);
						tryWorkBitmap(bm2, *fastAniso, PassFamily::Composite, 1.0f, compY0, compY1);
					}
					if (allLinearConfirmed()) {
						finalizeLinear();
						return true;
					}
				}
			}
		}

		// Pass 4: Unsharp mask sharpening (defeats soft-focus / blurred 1D and 2D barcodes)
		if (!roi.isStacked) {
			Image sharp = UnsharpMaskROI(workCrop, 2, 2.0f);
			const MultiFormatReader& rdr4 =
				(roi.isAnisotropic && fastAniso) ? *fastAniso : ((!roi.isAnisotropic && isoFastReader) ? *isoFastReader : *primaryReader);
			HybridBinarizer bm1(sharp);
			tryWorkBitmap(bm1, rdr4, PassFamily::Unsharp);
			if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
				finalizeLinear();
				return true;
			}
			if (!roi.isAnisotropic && roiW * roiH <= 90000) {
				LocalAdaptiveROIBinarizer bm2(sharp, 0.15f, std::clamp(std::min(roiW, roiH) / 6, 8, 18));
				if (tryWorkBitmap(bm2, rdr4, PassFamily::Unsharp)) {
					finalizeLinear();
					return true;
				}
			}

			if (roi.isAnisotropic && fastAniso) {
				int compY0 = 0, compY1 = 0;
				if (Image comp = SharpnessComposite1DROI(workCrop, compY0, compY1, true); comp.data()) {
					HybridBinarizer bm3(comp);
					tryWorkBitmap(bm3, *fastAniso, PassFamily::Composite, 1.0f, compY0, compY1);
					if (!allLinearConfirmed()) {
						LocalAdaptiveROIBinarizer bm4(comp);
						tryWorkBitmap(bm4, *fastAniso, PassFamily::Composite, 1.0f, compY0, compY1);
					}
					if (allLinearConfirmed()) {
						finalizeLinear();
						return true;
					}
				}
			}
		}

		// Pass 5a: 2x upscale for small/low-DPI ROIs (counting distinct SOURCE rows via up2xMinLines!)
		if ((roi.isAnisotropic && roiH <= 260 && roiW <= 680 && roiW * roiH <= 150000) ||
			(!roi.isAnisotropic && std::max(roiW, roiH) <= 240)) {
			Image up = Upscale2xROI(workCrop);
			HybridBinarizer bm(up);
			const MultiFormatReader* upRdr = roi.isStacked
												 ? stackedReader.get()
												 : (roi.isAnisotropic ? upAnisoReader.get()
																	  : (isoFastReader ? isoFastReader.get() : isoReader.get()));
			if (upRdr) {
				tryWorkBitmap(bm, *upRdr, PassFamily::Upscale2x, 2.0f);
				if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
			}
			if (!roi.isAnisotropic && !addedNonLinear && dmOnlyReader && std::max(roiW, roiH) <= 190) {
				Image up3 = Upscale3xROI(workCrop);
				HybridBinarizer bm3(up3);
				if (tryWorkBitmap(bm3, *dmOnlyReader, PassFamily::Upscale2x, 3.0f)) {
					finalizeLinear();
					return true;
				}
			}
			if (roi.isAnisotropic && upFastAniso && upAnisoReader) {
				if (roiH <= 160) {
					GlobalHistogramBinarizer gbm(up);
					tryWorkBitmap(gbm, *upAnisoReader, PassFamily::Upscale2x, 2.0f);
					if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
						finalizeLinear();
						return true;
					}
				}
				LocalAdaptiveROIBinarizer bm2(up);
				tryWorkBitmap(bm2, *upFastAniso, PassFamily::Upscale2x, 2.0f);
				if (allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
			}
		}

#ifdef ZXING_ENABLE_1D
		// Pass 5b0: Zero-threshold multi-band PSF matched-filter Code 128 fallback BEFORE 2x downscale!
		if (roi.isAnisotropic && !roi.isStacked && opts.hasAnyFormat(BarcodeFormat::Code128)) {
			if (auto mf = DecodeCode128MatchedFilterROI(workCrop, reqMfBands); !mf.empty()) {
				recordResults(std::move(mf), PassFamily::MatchedFilter);
				if (allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
			}
		}
#endif

#ifdef ZXING_ENABLE_PDF417
		// Pass 5b1: Zero-threshold grayscale grid-locked PSF matched-filter + erasure-RS PDF417 fallback!
		if (roi.isAnisotropic && opts.hasAnyFormat(BarcodeFormat::PDF417) && !addedNonLinear && linearClusters.empty() &&
			roiW >= 110 && roiH >= 28) {
			if (auto pf = DecodePDF417MatchedFilterROI(workCrop); !pf.empty()) {
				for (auto& r : pf) {
					r.d->position = MapPositionToFullImage(r.position(), roi, roiW, roiH, 1.0f);
					r.d->isInverted = inverted;
					if (pushAccepted(std::move(r), roi))
						addedNonLinear = true;
				}
				if (addedNonLinear)
					return true;
			}
		}
#endif

		// Pass 5b: 2x downscale for huge 300/400 DPI ROIs
		if (std::max(roiW, roiH) > 600) {
			if (Image down = Downscale2xROI(workCrop); down.data()) {
				HybridBinarizer bm(down);
				tryWorkBitmap(bm, *primaryReader, PassFamily::Downscale2x, 0.5f);
				if ((addedNonLinear && linearClusters.empty()) || allLinearConfirmed()) {
					finalizeLinear();
					return true;
				}
			}
		}

		// Pass 5b2: Tightly-gated sheared KV PDF417 fallback (+/- 4 deg horizontal-row alignment when shear tilts bars vs rows).
		// Requires non-zero unused Reed-Solomon capacity (UEC >= 0.20) to prevent RS miscorrection on heavily degraded symbols!
		if (roi.isAnisotropic && !roi.isStacked && stackedReader && roi.coherence >= 0.45f && roiW >= 460 && roiH >= 170) {
			constexpr float kShearDelta = 4.0f * float(std::numbers::pi) / 180.0f;
			for (float delta : {-kShearDelta, kShearDelta}) {
				ROICandidate sRoi = roi;
				sRoi.angleRad = roi.angleRad + delta;
				sRoi.halfU = std::min(sRoi.halfU * 1.15f, float(std::max(lumIv.width(), lumIv.height())) * 0.5f);
				int sw = 0, sh = 0;
				uint8_t sbl = 240;
				Image sCrop = WarpROI(lumIv, sRoi, sw, sh, sbl);
				Image sInv;
				ImageView sWork = sCrop;
				if (inverted) {
					sInv = InvertGrayROI(sCrop);
					sWork = sInv;
				}
				HybridBinarizer sbm(sWork);
				auto rs = stackedReader->read(sbm, std::clamp(remaining, 1, 4));
				std::erase_if(rs, [](const Barcode& b) {
					auto ex = b.extra("UEC");
					return ex.empty() || std::strtof(ex.c_str(), nullptr) < 0.20f;
				});
				bool gotPdf = false;
				for (auto& r : rs) {
					r.d->position = MapPositionToFullImage(r.position(), sRoi, sw, sh, 1.0f);
					r.d->isInverted = inverted;
					if (pushAccepted(std::move(r), sRoi)) {
						addedNonLinear = true;
						gotPdf = true;
					}
				}
				if (gotPdf)
					break;
			}
		}

		const bool addedLinear = finalizeLinear();
		return addedNonLinear || addedLinear;
	};

	auto processSingleRoi = [&](ROICandidate roi, bool allowBandSplit) {
		if (remaining <= 0)
			return;
		if (AlreadyCoveredByExisting(roi, existing) || AlreadyCoveredByExisting(roi, found))
			return;

		// Fast DataMatrix-only path for compact Pass-C 2D peaks (skips QR/Aztec/Sauvola/Unsharp -> ~1 ms per peak!)
		if (roi.isSmall2DPeak) {
			if (!dmOnlyReader)
				return;
			int roiW = 0, roiH = 0;
			uint8_t borderLum = 240;
			Image crop = WarpROI(lumIv, roi, roiW, roiH, borderLum);
			auto tryDm = [&](const ImageView& iv, float scale, bool inv) -> bool {
				HybridBinarizer bm(iv);
				auto rs = dmOnlyReader->read(bm, std::clamp(remaining, 1, 2));
				bool got = false;
				for (auto& r : rs) {
					r.d->position = MapPositionToFullImage(r.position(), roi, roiW, roiH, scale);
					r.d->isInverted = inv;
					if (pushAccepted(std::move(r), roi))
						got = true;
				}
				return got;
			};
			auto tryDmAllScales = [&](const ImageView& iv, bool inv) -> bool {
				if (tryDm(iv, 1.0f, inv))
					return true;
				if (tryDm(Upscale2xROI(iv), 2.0f, inv))
					return true;
				if (std::max(roiW, roiH) <= 170 && tryDm(Upscale3xROI(iv), 3.0f, inv))
					return true;
				return false;
			};
			if (!tryDmAllScales(crop, false) && opts.tryInvert() && IsLikelyInvertedSticker(crop, borderLum))
				tryDmAllScales(InvertGrayROI(crop), true);
			return;
		}

		const MultiFormatReader* primaryReader =
			roi.isStacked ? stackedReader.get() : (roi.isAnisotropic ? anisoReader.get() : isoReader.get());
		if (!primaryReader)
			return;

		int roiW = 0, roiH = 0;
		uint8_t borderLum = 240;
		Image crop = WarpROI(lumIv, roi, roiW, roiH, borderLum);

		// Reject text paragraphs & non-barcode clutter before running readers
		if (roi.isAnisotropic && !PassesAnisotropicBarcodeCheck(crop, roi.isStacked))
			return;

		// If this anisotropic ROI contains 2+ stacked horizontal bands separated by a white gap,
		// split and decode each stacked label independently so none are dropped!
		if (allowBandSplit && roi.isAnisotropic && !roi.isStacked) {
			if (auto subRois = SplitStackedBands(crop, roi); subRois.size() >= 2) {
				const size_t beforeCount = found.size();
				for (const auto& sub : subRois) {
					if (remaining <= 0)
						break;
					int sw = 0, sh = 0;
					uint8_t sbl = 240;
					Image sc = WarpROI(lumIv, sub, sw, sh, sbl);
					if (!PassesAnisotropicBarcodeCheck(sc, false))
						continue;
					if (!decodeOnePolarity(sub, sc, sw, sh, sbl, false, primaryReader) && opts.tryInvert() &&
						IsLikelyInvertedSticker(sc, sbl))
						decodeOnePolarity(sub, sc, sw, sh, sbl, true, primaryReader);
				}
				// If stacked sub-bands decoded >= 2 symbols (or ROI wasn't tall enough to be a single PDF417), we're done!
				if (found.size() >= beforeCount + 2 || roiH < 110 || !stackedReader)
					return;
				// Otherwise still give stackedReader a quick shot on the unsplit crop (e.g. a PDF417 split by a horizontal scratch)
				decodeOnePolarity(roi, crop, roiW, roiH, borderLum, false, stackedReader.get());
				return;
			}
		}

		// ALWAYS try normal polarity first; only try inverted fallback if normal polarity found nothing!
		if (!decodeOnePolarity(roi, crop, roiW, roiH, borderLum, false, primaryReader) && opts.tryInvert() &&
			IsLikelyInvertedSticker(crop, borderLum)) {
			decodeOnePolarity(roi, crop, roiW, roiH, borderLum, true, primaryReader);
		}
	};

	for (const auto& origRoi : rois) {
		if (remaining <= 0)
			break;
		processSingleRoi(origRoi, true);
	}

	if (found.size() > 1)
		ResolveLocationConflicts(found);

	return found;
}

} // namespace ZXing
