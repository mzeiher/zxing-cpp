/*
* Copyright 2019 Axel Waggershauser
*/
// SPDX-License-Identifier: Apache-2.0

#include "ReadBarcode.h"
#include "ReaderOptions.h"
#include "BarcodeData.h"
#include "Version.h"

#include <utility>


#ifdef ZXING_READERS
#include "BarcodeLocalizer.h"
#include "GlobalHistogramBinarizer.h"
#include "HybridBinarizer.h"
#include "MultiFormatReader.h"
#include "Pattern.h"
#include "ThresholdBinarizer.h"
#endif

#include <climits>
#include <cmath>
#include <memory>
#include <stdexcept>

#ifdef PRINT_DEBUG
#include "BitMatrixIO.h"
#endif

namespace ZXing {

// ==============================================================================
// ReaderOptions implementation
// ==============================================================================

struct ReaderOptions::Data
{
	bool tryHarder                : 1 = true;
	bool tryRotate                : 1 = true;
	bool tryInvert                : 1 = true;
	bool tryDownscale             : 1 = true;
	bool tryDenoise               : 1 = false;
	bool isPure                   : 1 = false;
	bool validateOptionalChecksum : 1 = false;
	bool returnErrors             : 1 = false;
	uint8_t downscaleFactor       : 3 = 3; // values 2, 3, 4
	EanAddOnSymbol eanAddOnSymbol : 2 = EanAddOnSymbol::Ignore;
	Binarizer binarizer           : 2 = Binarizer::LocalAverage;
	TextMode textMode             : 3 = TextMode::HRI;
	CharacterSet characterSet     : 6 = CharacterSet::Unknown;

	uint8_t minLineCount          = 2;
	uint8_t maxNumberOfSymbols    = 0xff;
	uint16_t downscaleThreshold   = 500;
	BarcodeFormats formats        = {};
};

ReaderOptions::ReaderOptions() : d(std::make_unique<Data>()) {}
ReaderOptions::~ReaderOptions() = default;

// copy
ReaderOptions::ReaderOptions(const ReaderOptions& other) : d(std::make_unique<Data>(*other.d)) {}
ReaderOptions& ReaderOptions::operator=(const ReaderOptions& other)
{
	if (this != &other)
		d = std::make_unique<Data>(*other.d);
	return *this;
}

// move
ReaderOptions::ReaderOptions(ReaderOptions&&) noexcept = default;
ReaderOptions& ReaderOptions::operator=(ReaderOptions&&) noexcept = default;

const BarcodeFormats& ReaderOptions::formats() const noexcept { return d->formats; }
ReaderOptions& ReaderOptions::formats(BarcodeFormats&& v) & { return (void)(d->formats = std::move(v)), *this; }
ReaderOptions&& ReaderOptions::formats(BarcodeFormats&& v) && { return (void)(d->formats = std::move(v)), std::move(*this); }

#define ZX_PROPERTY(TYPE, NAME, SETTER) \
	TYPE ReaderOptions::NAME() const noexcept { return d->NAME; } \
	ReaderOptions& ReaderOptions::NAME(TYPE v) & { return (void)(d->NAME = std::move(v)), *this; } \
	ReaderOptions&& ReaderOptions::NAME(TYPE v) && { return (void)(d->NAME = std::move(v)), std::move(*this); }

ZX_PROPERTY(bool, tryHarder, setTryHarder)
ZX_PROPERTY(bool, tryRotate, setTryRotate)
ZX_PROPERTY(bool, tryInvert, setTryInvert)
ZX_PROPERTY(bool, tryDownscale, setTryDownscale)
ZX_PROPERTY(bool, tryDenoise, setTryDenoise)
ZX_PROPERTY(Binarizer, binarizer, setBinarizer)
ZX_PROPERTY(bool, isPure, setIsPure)
ZX_PROPERTY(uint16_t, downscaleThreshold, setDownscaleThreshold)
ZX_PROPERTY(uint8_t, downscaleFactor, setDownscaleFactor)
ZX_PROPERTY(uint8_t, minLineCount, setMinLineCount)
ZX_PROPERTY(uint8_t, maxNumberOfSymbols, setMaxNumberOfSymbols)
ZX_PROPERTY(bool, validateOptionalChecksum, setValidateOptionalChecksum)
ZX_PROPERTY(bool, returnErrors, setReturnErrors)
ZX_PROPERTY(EanAddOnSymbol, eanAddOnSymbol, setEanAddOnSymbol)
ZX_PROPERTY(TextMode, textMode, setTextMode)
ZX_PROPERTY(CharacterSet, characterSet, setCharacterSet)

#undef ZX_PROPERTY

ReaderOptions& ReaderOptions::characterSet(std::string_view v) &
{
	d->characterSet = CharacterSetFromString(v);
	return *this;
}
ReaderOptions&& ReaderOptions::characterSet(std::string_view v) &&
{
	d->characterSet = CharacterSetFromString(v);
	return std::move(*this);
}

bool ReaderOptions::hasFormat(const BarcodeFormats& formats) const noexcept
{
	return d->formats.empty() || std::any_of(formats.begin(), formats.end(), [this](BarcodeFormat bt) { return bt <= d->formats; });
}

bool ReaderOptions::hasAnyFormat(const BarcodeFormats& formats) const noexcept
{
	return d->formats.empty() || std::any_of(formats.begin(), formats.end(), [this](BarcodeFormat bt) { return bt & d->formats; });
}

// ==============================================================================
// ReadBarcode implementation
// ==============================================================================

#ifdef ZXING_READERS

class LumImage : public Image
{
public:
	using Image::Image;

	uint8_t* data() { return const_cast<uint8_t*>(Image::data()); }
};

template<int STRIDE, typename P>
static LumImage ExtractLumStrided(const ImageView& iv, P projection)
{
	LumImage res(iv.width(), iv.height());
	const int w = iv.width();
	const int h = iv.height();
	auto* __restrict dst = res.data();

	for (int y = 0; y < h; ++y) {
		const uint8_t* __restrict src = iv.data(0, y);
		for (int x = 0; x < w; ++x)
			*dst++ = projection(src + x * STRIDE);
	}

	return res;
}

template<typename P>
static LumImage ExtractLum(const ImageView& iv, P projection)
{
	LumImage res(iv.width(), iv.height());
	const int w = iv.width();
	const int h = iv.height();
	const int stride = iv.pixStride();
	auto* __restrict dst = res.data();

	for (int y = 0; y < h; ++y) {
		const uint8_t* __restrict src = iv.data(0, y);
		for (int x = 0; x < w; ++x, src += stride)
			*dst++ = projection(src);
	}

	return res;
}

class LumImagePyramid
{
	std::vector<LumImage> buffers;

	template<int N>
	void addLayer()
	{
		auto siv = layers.back();
		buffers.emplace_back(siv.width() / N, siv.height() / N);
		layers.push_back(buffers.back());
		auto& div = buffers.back();
		auto* __restrict d = div.data();
		const int dw = div.width();
		const int dh = div.height();

		if (siv.pixStride() == 1) {
			for (int dy = 0; dy < dh; ++dy) {
				const uint8_t* rows[N];
				for (int ty = 0; ty < N; ++ty)
					rows[ty] = siv.data(0, dy * N + ty);
				for (int dx = 0; dx < dw; ++dx) {
					int sum = (N * N) / 2;
					const int sx = dx * N;
					for (int ty = 0; ty < N; ++ty)
						for (int tx = 0; tx < N; ++tx)
							sum += rows[ty][sx + tx];
					*d++ = static_cast<uint8_t>(sum / (N * N));
				}
			}
		} else {
			for (int dy = 0; dy < dh; ++dy)
				for (int dx = 0; dx < dw; ++dx) {
					int sum = (N * N) / 2;
					for (int ty = 0; ty < N; ++ty)
						for (int tx = 0; tx < N; ++tx)
							sum += *siv.data(dx * N + tx, dy * N + ty);
					*d++ = static_cast<uint8_t>(sum / (N * N));
				}
		}
	}

	void addLayer(int factor)
	{
		// help the compiler's auto-vectorizer by hard-coding the scale factor
		switch (factor) {
		case 2: addLayer<2>(); break;
		case 3: addLayer<3>(); break;
		case 4: addLayer<4>(); break;
		default: throw std::invalid_argument("Invalid ReaderOptions::downscaleFactor"); break;
		}
	}

public:
	std::vector<ImageView> layers;

	LumImagePyramid(const ImageView& iv, int threshold, int factor)
	{
		if (factor < 2)
			throw std::invalid_argument("Invalid ReaderOptions::downscaleFactor");

		layers.push_back(iv);
		// TODO: if only matrix codes were considered, then using std::min would be sufficient (see #425)
		while (threshold > 0 && std::max(layers.back().width(), layers.back().height()) > threshold &&
			   std::min(layers.back().width(), layers.back().height()) >= factor)
			addLayer(factor);
#if 0
		// Reversing the layers means we'd start with the smallest. that can make sense if we are only looking for a
		// single symbol. If we start with the higher resolution, we get better (high res) position information.
		// TODO: see if masking out higher res layers based on found symbols in lower res helps overall performance.
		std::reverse(layers.begin(), layers.end());
#endif
	}
};

ImageView SetupLumImageView(ImageView iv, LumImage& lum, const ReaderOptions& opts)
{
	if (iv.format() == ImageFormat::None)
		throw std::invalid_argument("Invalid image format");

	if (opts.binarizer() == Binarizer::GlobalHistogram || opts.binarizer() == Binarizer::LocalAverage) {
		// manually spell out the 3 most common pixel formats to get at least gcc to vectorize the code
		if (iv.format() == ImageFormat::RGB && iv.pixStride() == 3) {
			lum = ExtractLumStrided<3>(iv, [](const uint8_t* src) { return RGBToLum(src[0], src[1], src[2]); });
		} else if (iv.format() == ImageFormat::RGBA && iv.pixStride() == 4) {
			lum = ExtractLumStrided<4>(iv, [](const uint8_t* src) { return RGBToLum(src[0], src[1], src[2]); });
		} else if (iv.format() == ImageFormat::BGR && iv.pixStride() == 3) {
			lum = ExtractLumStrided<3>(iv, [](const uint8_t* src) { return RGBToLum(src[2], src[1], src[0]); });
		} else if (iv.format() != ImageFormat::Lum) {
			lum = ExtractLum(iv, [r = RedIndex(iv.format()), g = GreenIndex(iv.format()), b = BlueIndex(iv.format())](
									 const uint8_t* src) { return RGBToLum(src[r], src[g], src[b]); });
		} else if (iv.pixStride() != 1) {
			// GlobalHistogram and LocalAverage need dense line memory layout
			lum = ExtractLum(iv, [](const uint8_t* src) { return *src; });
		}
		if (lum.data())
			return lum;
	}
	return iv;
}

std::unique_ptr<BinaryBitmap> CreateBitmap(ZXing::Binarizer binarizer, const ImageView& iv)
{
	switch (binarizer) {
	case Binarizer::BoolCast: return std::make_unique<ThresholdBinarizer>(iv, 0);
	case Binarizer::FixedThreshold: return std::make_unique<ThresholdBinarizer>(iv, 127);
	case Binarizer::GlobalHistogram: return std::make_unique<GlobalHistogramBinarizer>(iv);
	case Binarizer::LocalAverage: return std::make_unique<HybridBinarizer>(iv);
	}
	return {}; // silence gcc warning
}

Barcode ReadBarcode(const ImageView& _iv, const ReaderOptions& opts)
{
	return FirstOrDefault(ReadBarcodes(_iv, ReaderOptions(opts).maxNumberOfSymbols(1)));
}

Barcodes ReadBarcodes(const ImageView& _iv, const ReaderOptions& opts)
{
	if (sizeof(PatternType) < 4 && (_iv.width() > 0xffff || _iv.height() > 0xffff))
		throw std::invalid_argument("Maximum image width/height is 65535");

	if (!_iv.data() || _iv.width() * _iv.height() == 0)
		throw std::invalid_argument("ImageView is null/empty");

	LumImage lum;
	ImageView iv = SetupLumImageView(_iv, lum, opts);
	ReaderOptions fullResOpts = opts;
	fullResOpts.tryDownscale(false);
	MultiFormatReader reader(fullResOpts);

	if (opts.isPure()) {
		auto res = reader.read(*CreateBitmap(opts.binarizer(), iv), 1);
		if (!res.empty())
			res.front().setReaderOptions(opts);
		return res;
	}

	std::unique_ptr<MultiFormatReader> downscaledReader;
	LumImagePyramid pyramid(iv, opts.downscaleThreshold() * opts.tryDownscale(), opts.downscaleFactor());
	if (pyramid.layers.size() > 1)
		downscaledReader = std::make_unique<MultiFormatReader>(opts);

	std::unique_ptr<MultiFormatReader> closedReader;
	using enum BarcodeFormat;
	BarcodeFormats formatsBenefittingFromClosing = Aztec | DataMatrix | QRCode;
	ReaderOptions closedOptions = opts;
	if (opts.tryDenoise() && opts.hasAnyFormat(formatsBenefittingFromClosing)) {
		closedOptions.formats(opts.formats().empty() ? formatsBenefittingFromClosing : formatsBenefittingFromClosing & opts.formats());
		closedReader = std::make_unique<MultiFormatReader>(closedOptions);
	}

	auto isDuplicate = [](const Barcodes& list, const Barcode& r) {
		return std::any_of(list.begin(), list.end(), [&](const Barcode& e) {
			if (e == r)
				return true;
			if (e.format() != r.format() || e.bytes() != r.bytes() || e.error() != r.error())
				return false;
			return BarcodesAtSameLocation(e.position(), r.position());
		});
	};

	// On large bright-background document pages where the polarity-invariant ROI localizer will run,
	// skip redundant full-page inverted Pass-1 scans (~30-40% decode speedup); dark-background stickers
	// on white pages are detected by FindBarcodeROIs (Scharr tensor is polarity-invariant) and decoded
	// via ROI-level inversion! Keep full-page invert for small crops, dark pages, or when ROI is off.
	const bool willRunRoiLocalizer = opts.tryHarder() && opts.tryRotate() && iv.format() == ImageFormat::Lum;
	bool skipFullPageInvert = false;
	if (opts.tryInvert() && willRunRoiLocalizer && std::max(iv.width(), iv.height()) > 900) {
		int64_t lumSum = 0;
		int lumCnt = 0;
		const int sy = std::max(1, iv.height() / 32);
		const int sx = std::max(1, iv.width() / 32);
		for (int y = sy / 2; y < iv.height(); y += sy) {
			const uint8_t* row = iv.data(0, y);
			for (int x = sx / 2; x < iv.width(); x += sx) {
				lumSum += row[x];
				++lumCnt;
			}
		}
		if (lumCnt > 0 && lumSum >= int64_t(lumCnt) * 145)
			skipFullPageInvert = true;
	}

	Barcodes res;
	int maxSymbols = opts.maxNumberOfSymbols() ? opts.maxNumberOfSymbols() : INT_MAX;
	for (auto&& iv : pyramid.layers) {
		auto bitmap = CreateBitmap(opts.binarizer(), iv);
#ifdef PRINT_DEBUG_
		static int l = 0;
		SaveAsPBM(*bitmap->getBitMatrix(), "layer-" + std::to_string(l++) + ".pnm");
#endif
		for (int close = 0; close <= (closedReader && iv.height() >= 3 ? 1 : 0); ++close) {
			if (close) {
				// if we already inverted the image in the first round, we need to undo that first
				if (bitmap->inverted())
					bitmap->invert();
				bitmap->close();
			}

			// TODO: check if closing after invert would be beneficial
			const auto& activeReader = (iv.width() != _iv.width() && downscaledReader) ? *downscaledReader : reader;
			const bool doInvert = opts.tryInvert() && !close && !skipFullPageInvert;
			for (int invert = 0; invert <= static_cast<int>(doInvert); ++invert) {
				if (invert)
					bitmap->invert();
				auto rs = (close ? *closedReader : activeReader).read(*bitmap, maxSymbols);
				for (auto& r : rs) {
					if (iv.width() != _iv.width())
						r.d->position = Scale(r.position(), _iv.width() / iv.width());
					if (!isDuplicate(res, r)) {
						r.setReaderOptions(opts);
						r.d->isInverted = bitmap->inverted();
						res.push_back(std::move(r));
						--maxSymbols;
					}
				}
				if (maxSymbols <= 0)
					return res;
			}
		}
	}

	// Cheap dark-patch detector for large bright pages when full-page Pass-1 invert is skipped:
	// locates localized dark/inverted stickers (even 2-4 module dark margin at 150-400 dpi) in < 0.6 ms
	// and runs full inverted Pass-1 decoding ONLY on those small crops instead of the whole page!
	if (skipFullPageInvert && maxSymbols > 0) {
		const int w = iv.width(), h = iv.height();
		const int cell = std::clamp(std::min(w, h) / 150, 8, 20);
		const int step = (cell >= 12) ? 2 : 1;
		const int cw = w / cell, ch = h / cell;
		if (cw >= 4 && ch >= 4) {
			// Bitmask per cell: bit 0 = isDark (sticker body or border), bit 1 = isCoreDark (solid dark border/margin),
			// bit 2 = hasContrast (white modules/bars present inside or adjacent to dark region).
			std::vector<uint8_t> flags(static_cast<size_t>(cw) * ch, 0);
			for (int cy = 0; cy < ch; ++cy) {
				const int y0 = cy * cell, y1 = std::min(h, y0 + cell);
				for (int cx = 0; cx < cw; ++cx) {
					const int x0 = cx * cell, x1 = std::min(w, x0 + cell);
					int sum = 0, dark = 0, cnt = 0;
					uint8_t mn = 255, mx = 0;
					for (int y = y0; y < y1; y += step) {
						const uint8_t* r = iv.data(0, y);
						for (int x = x0; x < x1; x += step) {
							const uint8_t v = r[x];
							sum += v;
							if (v <= 125)
								++dark;
							if (v < mn) mn = v;
							if (v > mx) mx = v;
							++cnt;
						}
					}
					if (cnt == 0)
						continue;
					const int mean = sum / cnt;
					const int darkPct = (dark * 100) / cnt;
					uint8_t f = 0;
					if (mean < 175 && darkPct >= 42)
						f |= 1;
					if (mean <= 125 && darkPct >= 62)
						f |= 2;
					if (int(mx) - int(mn) >= 55)
						f |= 4;
					flags[static_cast<size_t>(cy) * cw + cx] = f;
				}
			}

			struct PatchBox { int x0, y0, x1, y1, score; };
			std::vector<PatchBox> patches;
			std::vector<uint8_t> visited(flags.size(), 0);
			std::vector<int> q;
			q.reserve(128);
			const int pad = std::max(24, cell * 3);

			for (int sy = 0; sy < ch; ++sy) {
				for (int sx = 0; sx < cw; ++sx) {
					const int sidx = sy * cw + sx;
					if (!(flags[sidx] & 1) || visited[sidx])
						continue;
					q.clear();
					q.push_back(sidx);
					visited[sidx] = 1;
					int minX = sx, maxX = sx, minY = sy, maxY = sy;
					int coreDark = 0, contrastCells = 0;
					for (size_t qi = 0; qi < q.size(); ++qi) {
						const int idx = q[qi];
						const int x = idx % cw, y = idx / cw;
						minX = std::min(minX, x);
						maxX = std::max(maxX, x);
						minY = std::min(minY, y);
						maxY = std::max(maxY, y);
						if (flags[idx] & 2) ++coreDark;
						if (flags[idx] & 4) ++contrastCells;
						for (int dy = -1; dy <= 1; ++dy) {
							const int ny = y + dy;
							if (ny < 0 || ny >= ch) continue;
							for (int dx = -1; dx <= 1; ++dx) {
								const int nx = x + dx;
								if ((dx == 0 && dy == 0) || nx < 0 || nx >= cw) continue;
								const int nidx = ny * cw + nx;
								if (!visited[nidx] && (flags[nidx] & 1)) {
									visited[nidx] = 1;
									q.push_back(nidx);
								}
							}
						}
					}
					const int bw = (maxX - minX + 1) * cell;
					const int bh = (maxY - minY + 1) * cell;
					if (coreDark < 3 || contrastCells < 2)
						continue;
					if (std::max(bw, bh) < 24 || std::min(bw, bh) < 16)
						continue;
					if (int64_t(bw) * bh > int64_t(w) * h / 2)
						continue;

					const int px0 = std::max(0, minX * cell - pad) & ~7;
					const int py0 = std::max(0, minY * cell - pad) & ~7;
					const int px1 = std::min(w, ((maxX + 1) * cell + pad + 7) & ~7);
					const int py1 = std::min(h, ((maxY + 1) * cell + pad + 7) & ~7);

					// Skip patches whose center is already covered by a Pass-1 normal-polarity barcode
					const int pcx = (px0 + px1) / 2, pcy = (py0 + py1) / 2;
					bool covered = false;
					for (const auto& b : res) {
						const auto& p = b.position();
						int bMinX = std::min({p[0].x, p[1].x, p[2].x, p[3].x}) - 8;
						int bMaxX = std::max({p[0].x, p[1].x, p[2].x, p[3].x}) + 8;
						int bMinY = std::min({p[0].y, p[1].y, p[2].y, p[3].y}) - 8;
						int bMaxY = std::max({p[0].y, p[1].y, p[2].y, p[3].y}) + 8;
						if (pcx >= bMinX && pcx <= bMaxX && pcy >= bMinY && pcy <= bMaxY) {
							covered = true;
							break;
						}
					}
					if (!covered)
						patches.push_back({px0, py0, px1, py1, coreDark * contrastCells});
				}
			}

			std::sort(patches.begin(), patches.end(), [](const PatchBox& a, const PatchBox& b) { return a.score > b.score; });
			if (patches.size() > 64)
				patches.resize(64);

			ReaderOptions invPatchLinearOpts = opts;
			BarcodeFormats allLinear(BarcodeFormat::AllLinear);
			BarcodeFormats invLinearFormats = opts.formats().empty() ? allLinear : (allLinear & opts.formats());
			invPatchLinearOpts.formats(invLinearFormats).tryDownscale(false);
			std::unique_ptr<MultiFormatReader> invPatchLinearReader;
			if (!invLinearFormats.empty())
				invPatchLinearReader = std::make_unique<MultiFormatReader>(invPatchLinearOpts);

			auto hasCleanItfQuietZones = [](const ImageView& invPatch, const Position& pos) -> bool {
				const float dx = float(pos[1].x - pos[0].x);
				const float dy = float(pos[1].y - pos[0].y);
				const float len = std::hypot(dx, dy);
				if (len < 24.0f)
					return false;
				const float ux = dx / len, uy = dy / len;
				const int pw = invPatch.width(), ph = invPatch.height();
				// Sample luminance range along the decoded barcode span to get an adaptive threshold
				uint8_t lo = 255, hi = 0;
				const float midX0 = 0.5f * (pos[0].x + pos[3].x);
				const float midY0 = 0.5f * (pos[0].y + pos[3].y);
				const float midX1 = 0.5f * (pos[1].x + pos[2].x);
				const float midY1 = 0.5f * (pos[1].y + pos[2].y);
				for (int s = 0; s <= 24; ++s) {
					float t = s / 24.0f;
					int x = std::clamp(static_cast<int>(std::lround(midX0 + t * (midX1 - midX0))), 0, pw - 1);
					int y = std::clamp(static_cast<int>(std::lround(midY0 + t * (midY1 - midY0))), 0, ph - 1);
					uint8_t v = *invPatch.data(x, y);
					if (v < lo) lo = v;
					if (v > hi) hi = v;
				}
				if (int(hi) - int(lo) < 35)
					return false;
				const int thr = (int(lo) + int(hi)) / 2;
				// Check both ends (before start and after stop) for a clean bright quiet zone (no adjacent tilted bars!)
				const int qzSteps = std::clamp(static_cast<int>(std::lround(len * 0.06f)), 6, 16);
				auto checkEnd = [&](float sx, float sy, float dir) -> bool {
					int bright = 0, tested = 0;
					for (int k = 2; k <= qzSteps; ++k) {
						int x = static_cast<int>(std::lround(sx + dir * k * ux));
						int y = static_cast<int>(std::lround(sy + dir * k * uy));
						if (x < 0 || x >= pw || y < 0 || y >= ph)
							break;
						++tested;
						if (*invPatch.data(x, y) > thr)
							++bright;
					}
					return tested >= 4 && bright * 10 >= tested * 9;
				};
				return checkEnd(midX0, midY0, -1.0f) && checkEnd(midX1, midY1, 1.0f);
			};

			for (const auto& pb : patches) {
				if (maxSymbols <= 0)
					break;
				auto patchIv = iv.cropped(pb.x0, pb.y0, pb.x1 - pb.x0, pb.y1 - pb.y0);
				LumImagePyramid patchPyr(patchIv, opts.downscaleThreshold(), opts.downscaleFactor());
				const size_t beforePatch = res.size();
				for (auto&& piv : patchPyr.layers) {
					auto pbm = CreateBitmap(opts.binarizer(), piv);
					// Materialize the BitMatrix on the un-inverted patch BEFORE invert() so HybridBinarizer's
					// flat-block blackPoint heuristic behaves identically to full-page Pass-1 invert (and flipAll() runs!).
					(void)pbm->getBitMatrix();
					pbm->invert();
					const auto& activeReader = (piv.width() != patchIv.width() && downscaledReader) ? *downscaledReader : reader;
					auto rs = activeReader.read(*pbm, maxSymbols);
					for (auto& r : rs) {
						if (piv.width() != patchIv.width())
							r.d->position = Scale(r.position(), patchIv.width() / piv.width());
						for (int k = 0; k < 4; ++k) {
							r.d->position[k].x += pb.x0;
							r.d->position[k].y += pb.y0;
						}
						if (!isDuplicate(res, r)) {
							r.setReaderOptions(opts);
							r.d->isInverted = true;
							res.push_back(std::move(r));
							--maxSymbols;
						}
					}
					if (maxSymbols <= 0)
						break;
				}
				// If a dark patch yielded nothing via BitMatrix inversion and 1D formats are enabled,
				// also try pixel-inverted luminance (GlobalHistogramBinarizer's 1D row path does not honor BitMatrix::flipAll).
				// Exclude DXFilmEdge (false-positives on bold headings over grey bars) and guard ITF against truncated diagonal cuts!
				if (res.size() == beforePatch && maxSymbols > 0 && invPatchLinearReader &&
					std::max(pb.x1 - pb.x0, pb.y1 - pb.y0) >= 88) {
					const int pw = pb.x1 - pb.x0, ph = pb.y1 - pb.y0;
					LumImage invPatch(pw, ph);
					auto* __restrict dst = invPatch.data();
					for (int y = 0; y < ph; ++y) {
						const uint8_t* __restrict src = iv.data(pb.x0, pb.y0 + y);
						for (int x = 0; x < pw; ++x)
							*dst++ = static_cast<uint8_t>(255 - src[x]);
					}
					auto pbm = CreateBitmap(opts.binarizer(), invPatch);
					auto rs = invPatchLinearReader->read(*pbm, maxSymbols);
					const int minItfLines = std::max(4, int(opts.minLineCount()) * 2);
					for (auto& r : rs) {
						if (r.format() == BarcodeFormat::DXFilmEdge)
							continue;
						if (r.format() == BarcodeFormat::ITF &&
							(r.lineCount() < minItfLines || !hasCleanItfQuietZones(invPatch, r.position())))
							continue;
						for (int k = 0; k < 4; ++k) {
							r.d->position[k].x += pb.x0;
							r.d->position[k].y += pb.y0;
						}
						if (!isDuplicate(res, r)) {
							r.setReaderOptions(opts);
							r.d->isInverted = true;
							res.push_back(std::move(r));
							--maxSymbols;
						}
					}
				}
			}
		}
	}

	if (maxSymbols > 0 && opts.tryHarder() && opts.tryRotate() && iv.format() == ImageFormat::Lum) {
		auto roiRes = DetectAndReadDeskewedROIs(iv, opts, reader, res, maxSymbols);
		for (auto& r : roiRes) {
			if (!isDuplicate(res, r)) {
				res.push_back(std::move(r));
				--maxSymbols;
				if (maxSymbols <= 0)
					break;
			}
		}
	}

	if (res.size() > 1)
		ResolveLocationConflicts(res);

	if (opts.returnErrors()) {
		// if symbols overlap and one is in error remove it
		for (auto a = res.begin(); a != res.end(); ++a)
			for (auto b = std::next(a); b != res.end(); ++b)
				if (HaveIntersectingBoundingBoxes(a->position(), b->position()) && (a->error() != b->error()))
					*(a->error() ? a : b) = BarcodeData();

		std::erase_if(res, [](auto&& r) { return r.format() == BarcodeFormat::None; });
	}

	return res;
}

#else // ZXING_READERS

Barcode ReadBarcode(const ImageView&, const ReaderOptions&)
{
	throw std::runtime_error("This build of zxing-cpp does not support reading barcodes.");
}

Barcodes ReadBarcodes(const ImageView&, const ReaderOptions&)
{
	throw std::runtime_error("This build of zxing-cpp does not support reading barcodes.");
}

#endif // ZXING_READERS

} // ZXing
