/*
 * Copyright 2026
 */
// SPDX-License-Identifier: Apache-2.0

#include "BarcodeData.h"
#include "BarcodeLocalizer.h"
#include "BarcodeLocalizerTestData.h"
#include "BitMatrix.h"
#include "MultiFormatWriter.h"
#include "ReadBarcode.h"
#include "ReaderOptions.h"

#include "gtest/gtest.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numbers>
#include <string>
#include <vector>

using namespace ZXing;

namespace {

static std::vector<uint8_t> RenderBitMatrixGray(const BitMatrix& bm, int scaleX, int scaleY, int quietX, int quietY,
												int& outW, int& outH)
{
	outW = bm.width() * scaleX + 2 * quietX;
	outH = bm.height() * scaleY + 2 * quietY;
	std::vector<uint8_t> img(static_cast<size_t>(outW) * outH, 255);
	for (int y = 0; y < bm.height(); ++y) {
		for (int x = 0; x < bm.width(); ++x) {
			if (!bm.get(x, y))
				continue;
			for (int dy = 0; dy < scaleY; ++dy)
				for (int dx = 0; dx < scaleX; ++dx)
					img[static_cast<size_t>(quietY + y * scaleY + dy) * outW + (quietX + x * scaleX + dx)] = 0;
		}
	}
	return img;
}

static std::vector<uint8_t> RotateIntoCanvas(const uint8_t* src, int sw, int sh, double angleDeg, int cw, int ch)
{
	std::vector<uint8_t> dst(static_cast<size_t>(cw) * ch, 255);
	const double rad = angleDeg * std::numbers::pi / 180.0;
	const double ca = std::cos(rad), sa = std::sin(rad);
	const double scx = sw * 0.5, scy = sh * 0.5;
	const double dcx = cw * 0.5, dcy = ch * 0.5;
	for (int y = 0; y < ch; ++y) {
		for (int x = 0; x < cw; ++x) {
			double dx = x - dcx;
			double dy = y - dcy;
			double sx = dx * ca + dy * sa + scx;
			double sy = -dx * sa + dy * ca + scy;
			if (sx >= 0 && sy >= 0 && sx < sw - 1 && sy < sh - 1) {
				int ix = static_cast<int>(sx), iy = static_cast<int>(sy);
				double tx = sx - ix, ty = sy - iy;
				double v0 = src[iy * sw + ix] * (1.0 - tx) + src[iy * sw + ix + 1] * tx;
				double v1 = src[(iy + 1) * sw + ix] * (1.0 - tx) + src[(iy + 1) * sw + ix + 1] * tx;
				dst[static_cast<size_t>(y) * cw + x] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(v0 * (1.0 - ty) + v1 * ty)), 0, 255));
			}
		}
	}
	return dst;
}

static std::vector<uint8_t> UpscaleBicubic(const uint8_t* src, int sw, int sh, int factor)
{
	const int dw = sw * factor, dh = sh * factor;
	std::vector<uint8_t> dst(static_cast<size_t>(dw) * dh, 255);
	auto cubic = [](double t) {
		t = std::abs(t);
		if (t <= 1.0)
			return 1.5 * t * t * t - 2.5 * t * t + 1.0;
		if (t < 2.0)
			return -0.5 * t * t * t + 2.5 * t * t - 4.0 * t + 2.0;
		return 0.0;
	};
	for (int y = 0; y < dh; ++y) {
		double sy = (y + 0.5) / factor - 0.5;
		int iy = static_cast<int>(std::floor(sy));
		for (int x = 0; x < dw; ++x) {
			double sx = (x + 0.5) / factor - 0.5;
			int ix = static_cast<int>(std::floor(sx));
			double val = 0.0, wsum = 0.0;
			for (int ky = -1; ky <= 2; ++ky) {
				int py = std::clamp(iy + ky, 0, sh - 1);
				double wy = cubic(sy - (iy + ky));
				for (int kx = -1; kx <= 2; ++kx) {
					int px = std::clamp(ix + kx, 0, sw - 1);
					double w = wy * cubic(sx - (ix + kx));
					val += w * src[py * sw + px];
					wsum += w;
				}
			}
			dst[static_cast<size_t>(y) * dw + x] =
				static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(val / wsum)), 0, 255));
		}
	}
	return dst;
}

// Draw a white-on-black sticker, rotated around the page center
static void DrawInvertedSticker(std::vector<uint8_t>& page, int W, int H, const BitMatrix& bm, double modPx, double rowPx,
								double padPx, double angleDeg)
{
	const double coreW = bm.width() * modPx, coreH = bm.height() * rowPx;
	const double sw = coreW + 2 * padPx, sh = coreH + 2 * padPx;
	const double rad = angleDeg * std::numbers::pi / 180.0;
	const double ca = std::cos(rad), sa = std::sin(rad);
	for (int y = 0; y < H; ++y)
		for (int x = 0; x < W; ++x) {
			const double dx = x - W / 2, dy = y - H / 2;
			const double u = dx * ca + dy * sa + sw / 2 - padPx, v = -dx * sa + dy * ca + sh / 2 - padPx;
			if (u < -padPx || v < -padPx || u >= coreW + padPx || v >= coreH + padPx)
				continue;
			const bool isBar = u >= 0 && v >= 0 && u < coreW && v < coreH && bm.get(int(u / modPx), int(v / rowPx));
			page[static_cast<size_t>(y) * W + x] = isBar ? 245 : 15;
		}
}

static ReaderOptions DefaultDocOptions()
{
	return ReaderOptions()
		.setTryHarder(true)
		.setTryRotate(true)
		.setTryInvert(true)
		.setTryDownscale(true)
		.setMinLineCount(2)
		.setMaxNumberOfSymbols(255);
}

} // namespace

TEST(BarcodeLocalizerTest, RealEdgeCase_PS26_7477_CCITT200)
{
	auto img = TestData::DecodeRLE(TestData::RealCode128_PS26_7477_RLE, sizeof(TestData::RealCode128_PS26_7477_RLE),
								   TestData::RealCode128_PS26_7477_W * TestData::RealCode128_PS26_7477_H);
	ImageView iv(img.data(), TestData::RealCode128_PS26_7477_W, TestData::RealCode128_PS26_7477_H, ImageFormat::Lum);

	auto res = ReadBarcodes(iv, DefaultDocOptions());
	ASSERT_EQ(res.size(), 1u);
	EXPECT_EQ(res[0].format(), BarcodeFormat::Code128);
	EXPECT_EQ(res[0].text(), "PS26-7477");
}

TEST(BarcodeLocalizerTest, RealEdgeCase_PS26_7440_JPEG200_And3xUpscaleSafety)
{
	auto img = TestData::DecodeRLE(TestData::RealCode128_PS26_7440_RLE, sizeof(TestData::RealCode128_PS26_7440_RLE),
								   TestData::RealCode128_PS26_7440_W * TestData::RealCode128_PS26_7440_H);
	const int w = TestData::RealCode128_PS26_7440_W;
	const int h = TestData::RealCode128_PS26_7440_H;

	// 1. Native 200 dpi crop must decode exact text "PS26-7440"
	{
		ImageView iv(img.data(), w, h, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u);
		EXPECT_EQ(res[0].format(), BarcodeFormat::Code128);
		EXPECT_EQ(res[0].text(), "PS26-7440");
	}

	// 2. 3x bicubic upscale with minLineCount=2 must decode exact "PS26-7440" (must not return empty OR wrong text like "S26-74%0")
	{
		auto up3 = UpscaleBicubic(img.data(), w, h, 3);
		ImageView iv(up3.data(), w * 3, h * 3, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u);
		EXPECT_EQ(res[0].format(), BarcodeFormat::Code128);
		EXPECT_EQ(res[0].text(), "PS26-7440");
	}
}

TEST(BarcodeLocalizerTest, DeduplicatesTiltedSingleCode_PreservesTwoSeparateIdenticalLabels)
{
	MultiFormatWriter writer(BarcodeFormat::Code128);
	writer.setMargin(0);
	auto bm = writer.encode(L"SAME-LABEL-01", 0, 1);

	int bw = 0, bh = 0;
	auto bar = RenderBitMatrixGray(bm, 2, 50, 20, 10, bw, bh);

	// 1. Single slightly tilted barcode must be returned ONCE (no duplicate between Pass 1 and deskewed ROI)
	{
		auto canvas = RotateIntoCanvas(bar.data(), bw, bh, 3.5, bw + 120, bh + 120);
		ImageView iv(canvas.data(), bw + 120, bh + 120, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u);
		EXPECT_EQ(res[0].text(), "SAME-LABEL-01");
	}

	// 2. Two physically separate labels with the EXACT SAME content must BOTH be returned!
	{
		const int cw = bw + 160;
		const int bandH = bh + 140;
		const int ch = bandH * 2 + 120;
		std::vector<uint8_t> canvas(static_cast<size_t>(cw) * ch, 255);
		auto top = RotateIntoCanvas(bar.data(), bw, bh, 15.0, cw, bandH);
		auto bot = RotateIntoCanvas(bar.data(), bw, bh, -14.0, cw, bandH);
		std::copy(top.begin(), top.end(), canvas.begin() + 20 * cw);
		std::copy(bot.begin(), bot.end(), canvas.begin() + (bandH + 100) * cw);

		ImageView iv(canvas.data(), cw, ch, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		ASSERT_EQ(res.size(), 2u);
		EXPECT_EQ(res[0].text(), "SAME-LABEL-01");
		EXPECT_EQ(res[1].text(), "SAME-LABEL-01");
	}
}

TEST(BarcodeLocalizerTest, TiltedMultiColumnPDF417)
{
	const std::string payload =
		"06\t\t15\t\tTestpatient\tErika\t19800512\tMusterstrasse 1\t10115\tBerlin\t"
		"A123456789\t109519005\t1000\t20261222\tKV-FORM-REGRESSION-TEST-PAYLOAD";
	MultiFormatWriter writer(BarcodeFormat::PDF417);
	writer.setMargin(0).setEccLevel(3);
	auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);

	int bw = 0, bh = 0;
	auto bar = RenderBitMatrixGray(bm, 3, 9, 24, 24, bw, bh);

	for (double angle : {15.0, 30.0, 60.0}) {
		const int diag = static_cast<int>(std::ceil(std::hypot(bw, bh))) + 80;
		auto canvas = RotateIntoCanvas(bar.data(), bw, bh, angle, diag, diag);
		ImageView iv(canvas.data(), diag, diag, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u) << "Failed at tilt angle " << angle;
		EXPECT_EQ(res[0].format(), BarcodeFormat::PDF417);
		EXPECT_EQ(res[0].text(), payload);
	}
}

TEST(BarcodeLocalizerTest, ObstructedQR_TwoFinderPatterns)
{
	const std::string payload = "https://example.org/order/2296758779105493797915237342515757679188";
	MultiFormatWriter writer(BarcodeFormat::QRCode);
	writer.setMargin(0).setEccLevel(4); // ECC M
	auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);

	const int modPx = 6;
	const int quiet = 40;
	int w = 0, h = 0;
	auto base = RenderBitMatrixGray(bm, modPx, modPx, quiet, quiet, w, h);

	const int fpPx = 7 * modPx;
	const int dimPx = bm.width() * modPx;
	struct Box { int x, y; const char* name; };
	Box corners[3] = {
		{quiet, quiet, "TL"},
		{quiet + dimPx - fpPx, quiet, "TR"},
		{quiet, quiet + dimPx - fpPx, "BL"},
	};

	for (const auto& c : corners) {
		auto img = base;
		// Completely erase one Finder Pattern with a white sticker/cover
		for (int y = c.y - 2; y < c.y + fpPx + 2; ++y)
			for (int x = c.x - 2; x < c.x + fpPx + 2; ++x)
				img[static_cast<size_t>(y) * w + x] = 255;

		ImageView iv(img.data(), w, h, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u) << "Failed with covered FP " << c.name;
		EXPECT_EQ(res[0].format(), BarcodeFormat::QRCode);
		EXPECT_EQ(res[0].text(), payload);
	}
}

TEST(BarcodeLocalizerTest, MatchedFilter_RejectsWhenOnlyOneBandValid)
{
	// PS26_7477 only decodes via DecodeCode128MatchedFilterROI; its barcode bars occupy y=[22..54], x=[31..230].
	// Overwrite the bottom half of the barcode bars (y=[38..54]) with a cyclically shifted copy of the top
	// half's own bars (preserving exact rowG ~120 so [y0, y1] spans both halves, while destroying the Code 128
	// in the bottom band so only band 0 decodes "PS26-7477").
	// Fails immediately if one band suffices (reqMatches lowered to 1).
	auto img = TestData::DecodeRLE(TestData::RealCode128_PS26_7477_RLE, sizeof(TestData::RealCode128_PS26_7477_RLE),
								   TestData::RealCode128_PS26_7477_W * TestData::RealCode128_PS26_7477_H);
	const int w = TestData::RealCode128_PS26_7477_W;
	const int h = TestData::RealCode128_PS26_7477_H;
	const auto orig = img;

	for (int y = 38; y <= 55; ++y) {
		const int srcY = 23 + (y - 38) % 14;
		for (int x = 31; x <= 230; ++x) {
			const int srcX = 31 + ((x - 31 + 67) % 200);
			img[static_cast<size_t>(y) * w + x] = orig[static_cast<size_t>(srcY) * w + srcX];
		}
	}

	ImageView iv(img.data(), w, h, ImageFormat::Lum);
	auto res = ReadBarcodes(iv, DefaultDocOptions());
	EXPECT_TRUE(res.empty()) << "Single valid matched-filter band must NOT suffice when minLineCount=2";
}

TEST(BarcodeLocalizerTest, CompositeAndUpscale_RejectSingleValidRow_NoBandCloning)
{
	// Construct a barcode strip where ONLY ONE SINGLE ROW contains a crisp Code 128 and all other rows
	// contain lower-contrast invalid vertical bars (so ROI localization + anisotropic check pass and
	// SharpnessComposite1DROI + Upscale2xROI both run on it).
	// Fails if SharpnessComposite1DROI clones a single sharp row across bands OR if Upscale2xROI fails
	// to count distinct source rows!
	MultiFormatWriter writer(BarcodeFormat::Code128);
	writer.setMargin(0);
	auto bm = writer.encode(L"CLONE-1ROW", 0, 1);

	const int modPx = 2;
	const int barW = bm.width() * modPx;
	const int quietX = 40;
	const int quietY = 30;
	const int barH = 44;
	const int w = barW + 2 * quietX;
	const int h = barH + 2 * quietY;
	std::vector<uint8_t> img(static_cast<size_t>(w) * h, 245);

	// Fill all bar rows with lower-contrast invalid alternating stripes (not a valid barcode)
	for (int y = quietY; y < quietY + barH; ++y) {
		for (int x = 0; x < barW; ++x)
			img[static_cast<size_t>(y) * w + (quietX + x)] = ((x / 3) % 2 == 0) ? 95 : 220;
	}

	// Place ONE single crisp Code 128 row right in the middle
	const int validY = quietY + barH / 2;
	for (int mx = 0; mx < bm.width(); ++mx) {
		uint8_t col = bm.get(mx, 0) ? 0 : 255;
		for (int dx = 0; dx < modPx; ++dx)
			img[static_cast<size_t>(validY) * w + (quietX + mx * modPx + dx)] = col;
	}

	ImageView iv(img.data(), w, h, ImageFormat::Lum);
	auto res = ReadBarcodes(iv, DefaultDocOptions());
	EXPECT_TRUE(res.empty()) << "A single valid source row must never pass minLineCount=2 via band cloning or 2x upscaling";
}

TEST(BarcodeLocalizerTest, MatchedFilter_RejectsMissingQuietZone)
{
	// Shade PS26_7477's left and right quiet zones (outside x=[31..230], y=[22..54]) to flat gray 188:
	// above the bar-edge threshold (~184) with zero gradient so xL0/xR0 still lock onto the exact
	// start/stop bars, yet below the quiet-zone brightness floor (~199).
	// Fails immediately if the quiet-zone check in DecodeCode128BandOneDir is removed!
	auto img = TestData::DecodeRLE(TestData::RealCode128_PS26_7477_RLE, sizeof(TestData::RealCode128_PS26_7477_RLE),
								   TestData::RealCode128_PS26_7477_W * TestData::RealCode128_PS26_7477_H);
	const int w = TestData::RealCode128_PS26_7477_W;
	const int h = TestData::RealCode128_PS26_7477_H;

	for (int y = 20; y <= 56; ++y) {
		for (int x = 0; x <= 29; ++x)
			img[static_cast<size_t>(y) * w + x] = 196;
		for (int x = 232; x < w; ++x)
			img[static_cast<size_t>(y) * w + x] = 196;
	}

	ImageView iv(img.data(), w, h, ImageFormat::Lum);
	auto res = ReadBarcodes(iv, DefaultDocOptions());
	EXPECT_TRUE(res.empty()) << "Matched filter must reject Code 128 when quiet zones are obstructed";
}

TEST(BarcodeLocalizerTest, PDF417_UECGuard_RejectsExhaustedReedSolomon)
{
	// Construct a PDF417 (ECC level 1: 4 EC codewords, max 2 errors):
	// - With 1 corrupted codeword (UEC = 0.50), tilted 15 deg must decode cleanly via ROI localizer.
	// - With 2 corrupted codewords (UEC = 0.00, 100% RS capacity exhausted), horizontal decode proves
	//   UEC == "0.00", while tilted 15 deg ROI fallback must REJECT it!
	// Fails immediately if the PDF417 UEC guard (<= 0.001f) is removed!
	const std::string payload = "PDF417-UEC-GUARD-TEST-PAYLOAD-1234567890";
	MultiFormatWriter writer(BarcodeFormat::PDF417);
	writer.setMargin(0).setEccLevel(1);
	auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);

	constexpr int rowH = 4;
	const int nRows = bm.height() / rowH;
	int pw = 0, ph = 0;
	auto base = RenderBitMatrixGray(bm, 3, 3, 24, 24, pw, ph);

	auto makeCorrupted = [&](int nErr) {
		auto cur = base;
		for (int e = 0; e < nErr; ++e) {
			int rRow = 1 + e;
			int srcRow = (rRow + 3) % nRows;
			for (int y = 0; y < rowH * 3; ++y)
				for (int x = 0; x < 17 * 3; ++x)
					cur[static_cast<size_t>(24 + rRow * rowH * 3 + y) * pw + (24 + 34 * 3 + x)] =
						base[static_cast<size_t>(24 + srcRow * rowH * 3 + y) * pw + (24 + 51 * 3 + x)];
		}
		return cur;
	};

	auto err1 = makeCorrupted(1);
	auto err2 = makeCorrupted(2);

	// 1. Sanity check: err2 really produces UEC == "0.00" when decoded directly at 0 deg (without ROI guard)
	{
		ReaderOptions flatOpts = DefaultDocOptions();
		flatOpts.setTryRotate(false).setTryDownscale(false).setFormats(BarcodeFormat::PDF417);
		auto r = ReadBarcodes({err2.data(), pw, ph, ImageFormat::Lum}, flatOpts);
		ASSERT_EQ(r.size(), 1u);
		EXPECT_EQ(r[0].extra("UEC"), "0.00");
	}

	const int diag = static_cast<int>(std::ceil(std::hypot(pw, ph))) + 80;
	ReaderOptions pdfOpts = DefaultDocOptions();
	pdfOpts.setFormats(BarcodeFormat::PDF417);

	// 2. Tilted 15 deg with 1 error (UEC=0.50) must still decode via ROI localizer
	{
		auto rot1 = RotateIntoCanvas(err1.data(), pw, ph, 15.0, diag, diag);
		auto r = ReadBarcodes({rot1.data(), diag, diag, ImageFormat::Lum}, pdfOpts);
		ASSERT_EQ(r.size(), 1u);
		EXPECT_EQ(r[0].text(), payload);
	}

	// 3. Tilted 15 deg with 2 errors (UEC=0.00) must be REJECTED by the ROI UEC guard
	{
		auto rot2 = RotateIntoCanvas(err2.data(), pw, ph, 15.0, diag, diag);
		auto r = ReadBarcodes({rot2.data(), diag, diag, ImageFormat::Lum}, pdfOpts);
		EXPECT_TRUE(r.empty()) << "PDF417 ROI fallback with UEC=0.00 must be rejected";
	}
}

TEST(BarcodeLocalizerTest, ConflictResolution_SameLocationDifferentTextReturnsNeither)
{
	auto make1D = [](const std::string& text, Position pos, int lineCount, int passCount) {
		BarcodeData bd = LinearBarcode(BarcodeFormat::Code128, text, pos[0].y, pos[0].x, pos[1].x, {});
		bd.position = pos;
		bd.lineCount = lineCount;
		bd.passCount = passCount;
		return Barcode(std::move(bd));
	};

	const Position pSame{PointI{100, 100}, PointI{300, 100}, PointI{300, 130}, PointI{100, 130}};
	const Position pOverlap{PointI{104, 106}, PointI{296, 106}, PointI{296, 126}, PointI{104, 126}};

	// 1. Conflicting texts with similar evidence -> return NEITHER
	{
		Barcodes list;
		list.push_back(make1D("PS26-0828", pSame, 2, 2));
		list.push_back(make1D("P&P6-0828", pOverlap, 2, 2));
		ResolveLocationConflicts(list);
		EXPECT_TRUE(list.empty());
	}

	// 2. Clearly stronger evidence wins (e.g., 4 independent passes / 12 lines vs 1 pass / 2 lines)
	{
		Barcodes list;
		list.push_back(make1D("PS26-0828", pSame, 12, 4));
		list.push_back(make1D("P&P6-0828", pOverlap, 2, 1));
		ResolveLocationConflicts(list);
		ASSERT_EQ(list.size(), 1u);
		EXPECT_EQ(list[0].text(), "PS26-0828");
	}

	// 3. Stacked tilted labels (gap 10 px at 30 deg, overlapping AABBs!) are NOT at the same location -> keep BOTH
	{
		const double rad = 30.0 * std::numbers::pi / 180.0;
		const double ca = std::cos(rad), sa = std::sin(rad);
		auto rotRect = [&](double cx, double cy, double hw, double hh) -> Position {
			auto pt = [&](double u, double v) -> PointI {
				return {static_cast<int>(std::lround(cx + u * ca - v * sa)),
						static_cast<int>(std::lround(cy + u * sa + v * ca))};
			};
			return {pt(-hw, -hh), pt(hw, -hh), pt(hw, hh), pt(-hw, hh)};
		};
		// Label height = 30 (hh = 15), gap = 10 -> center-to-center perpendicular distance = 40
		Position top = rotRect(250, 200, 110, 15);
		Position bot = rotRect(250 - 40 * sa, 200 + 40 * ca, 110, 15);
		EXPECT_FALSE(BarcodesAtSameLocation(top, bot));

		Barcodes list;
		list.push_back(make1D("PS26-1111", top, 6, 2));
		list.push_back(make1D("PS26-2222", bot, 6, 2));
		ResolveLocationConflicts(list);
		ASSERT_EQ(list.size(), 2u);
	}
}

TEST(BarcodeLocalizerTest, CompositePosition_MapsToBarcodeBandNotRoiTopEdge)
{
	// Create a partially blurred tilted Code 128 where alternating sub-strips within EACH vertical
	// third are blurred on left vs right (so individual rows fail, while SharpnessComposite1DROI
	// reconstructs all 3 disjoint bands) centered at cy = 180 in a tall canvas; verify its mapped
	// position stays centered near cy = 180, NOT erroneously mapped to the ROI's top edge!
	MultiFormatWriter writer(BarcodeFormat::Code128);
	writer.setMargin(0);
	auto bm = writer.encode(L"POS-CHECK-99", 0, 1);

	int bw = 0, bh = 0;
	auto bar = RenderBitMatrixGray(bm, 2, 60, 30, 30, bw, bh);
	auto blurBox = [&](int x0, int x1, int y0, int y1) {
		auto src = bar;
		for (int y = y0; y < y1; ++y)
			for (int x = x0; x < x1; ++x) {
				int s = 0, c = 0;
				for (int dx = -3; dx <= 3; ++dx) {
					int px = std::clamp(x + dx, 0, bw - 1);
					s += src[static_cast<size_t>(y) * bw + px];
					++c;
				}
				bar[static_cast<size_t>(y) * bw + x] = static_cast<uint8_t>(s / c);
			}
	};
	// Within each 20-px vertical third, blur right half of top 10 px and left half of bottom 10 px
	for (int b = 0; b < 3; ++b) {
		int y0 = 30 + b * 20;
		blurBox(bw / 2, bw - 10, y0, y0 + 10);
		blurBox(10, bw / 2, y0 + 10, y0 + 20);
	}

	const int cw = bw + 140, ch = 360;
	auto canvas = RotateIntoCanvas(bar.data(), bw, bh, 12.0, cw, ch);
	ImageView iv(canvas.data(), cw, ch, ImageFormat::Lum);
	auto res = ReadBarcodes(iv, DefaultDocOptions());
	ASSERT_EQ(res.size(), 1u);
	EXPECT_EQ(res[0].text(), "POS-CHECK-99");
	const auto center = Center(res[0].position());
	EXPECT_NEAR(center.y, ch / 2, 22) << "Decoded position must map to barcode center, not ROI top edge";
}

TEST(BarcodeLocalizerTest, StackedTiltedLabels_ReturnsBothIDs)
{
	MultiFormatWriter writer(BarcodeFormat::Code128);
	writer.setMargin(0);
	auto bm1 = writer.encode(L"PS26-1111", 0, 1);
	auto bm2 = writer.encode(L"PS26-2222", 0, 1);

	struct Case { int gap; double angle; };
	for (const auto& tc : {Case{10, 25.0}, Case{22, -32.0}}) {
		const int modPx = 2;
		const int barH = 34;
		const int bw = std::max(bm1.width(), bm2.width()) * modPx + 60;
		const int bh = barH * 2 + tc.gap + 60;
		std::vector<uint8_t> flat(static_cast<size_t>(bw) * bh, 245);
		auto draw = [&](const BitMatrix& bm, int y0) {
			int x0 = (bw - bm.width() * modPx) / 2;
			for (int y = y0; y < y0 + barH; ++y)
				for (int x = 0; x < bm.width(); ++x)
					if (bm.get(x, 0))
						for (int dx = 0; dx < modPx; ++dx)
							flat[static_cast<size_t>(y) * bw + (x0 + x * modPx + dx)] = 15;
		};
		draw(bm1, 30);
		draw(bm2, 30 + barH + tc.gap);

		const int diag = static_cast<int>(std::ceil(std::hypot(bw, bh))) + 60;
		auto canvas = RotateIntoCanvas(flat.data(), bw, bh, tc.angle, diag, diag);
		auto res = ReadBarcodes({canvas.data(), diag, diag, ImageFormat::Lum}, DefaultDocOptions());
		ASSERT_EQ(res.size(), 2u) << "Stacked labels failed at gap=" << tc.gap << " angle=" << tc.angle;
		bool got1 = false, got2 = false;
		for (const auto& r : res) {
			if (r.text() == "PS26-1111") got1 = true;
			if (r.text() == "PS26-2222") got2 = true;
		}
		EXPECT_TRUE(got1 && got2) << "Missing one stacked ID at gap=" << tc.gap << " angle=" << tc.angle;
	}
}

TEST(BarcodeLocalizerTest, Tilted45Deg1D_WithAdjacentBlackFormLine)
{
	// Regression for 45 deg 1D codes where a black form line near the outer ROI edge previously
	// fooled WarpROI's 2-pixel border luminance check into inverting a black-on-white barcode!
	for (auto fmt : {BarcodeFormat::Code39, BarcodeFormat::Code128}) {
		MultiFormatWriter writer(fmt);
		writer.setMargin(0);
		auto bm = writer.encode(L"A46059-26", 0, 1);
		int bw = 0, bh = 0;
		auto bar = RenderBitMatrixGray(bm, 3, 56, 36, 32, bw, bh);
		const int diag = static_cast<int>(std::ceil(std::hypot(bw, bh))) + 140;
		auto canvas = RotateIntoCanvas(bar.data(), bw, bh, 45.0, diag, diag);
		// Draw thick horizontal & vertical black form lines near outer corners of the 45-deg ROI
		for (int x = 0; x < diag; ++x)
			for (int dy = 0; dy < 5; ++dy)
				canvas[static_cast<size_t>(40 + dy) * diag + x] = 0;
		for (int y = 0; y < diag; ++y)
			for (int dx = 0; dx < 5; ++dx)
				canvas[static_cast<size_t>(y) * diag + (diag - 45 + dx)] = 0;

		auto res = ReadBarcodes({canvas.data(), diag, diag, ImageFormat::Lum}, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u) << "Failed 45 deg test for format " << ToString(fmt);
		EXPECT_EQ(res[0].format(), fmt);
		EXPECT_EQ(res[0].text(), "A46059-26");
	}
}

TEST(BarcodeLocalizerTest, InvertedBarcodeSticker_OnLargeWhiteA4Page)
{
	// Verifies Change #2: skipping redundant full-page inverted Pass 1 on large bright pages
	// still decodes inverted white-on-black 1D and 2D stickers via BarcodeLocalizer!
	const int W = 1200, H = 1600;
	std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);

	// 1. Inverted Code 128 sticker (white bars on black sticker)
	{
		MultiFormatWriter w128(BarcodeFormat::Code128);
		w128.setMargin(0);
		auto bm = w128.encode(L"INV-STICKER-128", 0, 1);
		const int modPx = 3, barH = 54, padX = 24, padY = 18;
		const int sw = bm.width() * modPx + 2 * padX;
		const int sh = barH + 2 * padY;
		const int ox = 220, oy = 320;
		for (int y = 0; y < sh; ++y)
			for (int x = 0; x < sw; ++x)
				page[static_cast<size_t>(oy + y) * W + (ox + x)] = 15;
		for (int y = 0; y < barH; ++y)
			for (int x = 0; x < bm.width(); ++x)
				if (bm.get(x, 0))
					for (int dx = 0; dx < modPx; ++dx)
						page[static_cast<size_t>(oy + padY + y) * W + (ox + padX + x * modPx + dx)] = 245;
	}

	// 2. Inverted QR sticker (white modules on black sticker)
	{
		MultiFormatWriter wqr(BarcodeFormat::QRCode);
		wqr.setMargin(0).setEccLevel(4);
		auto bm = wqr.encode(L"INV-QR-PAYLOAD-99", 0, 0);
		const int modPx = 5, pad = 20;
		const int sw = bm.width() * modPx + 2 * pad;
		const int sh = bm.height() * modPx + 2 * pad;
		const int ox = 700, oy = 820;
		for (int y = 0; y < sh; ++y)
			for (int x = 0; x < sw; ++x)
				page[static_cast<size_t>(oy + y) * W + (ox + x)] = 15;
		for (int y = 0; y < bm.height(); ++y)
			for (int x = 0; x < bm.width(); ++x)
				if (bm.get(x, y))
					for (int dy = 0; dy < modPx; ++dy)
						for (int dx = 0; dx < modPx; ++dx)
							page[static_cast<size_t>(oy + pad + y * modPx + dy) * W + (ox + pad + x * modPx + dx)] = 245;
	}

	auto res = ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions());
	bool got128 = false, gotQr = false;
	for (const auto& r : res) {
		if (r.format() == BarcodeFormat::Code128 && r.text() == "INV-STICKER-128")
			got128 = true;
		if (r.format() == BarcodeFormat::QRCode && r.text() == "INV-QR-PAYLOAD-99")
			gotQr = true;
	}
	EXPECT_TRUE(got128) << "Inverted Code 128 sticker missed on large bright A4 page";
	EXPECT_TRUE(gotQr) << "Inverted QR sticker missed on large bright A4 page";
}

TEST(BarcodeLocalizerTest, PDF417MatchedFilter_RecoversWarpedAndObstructedLowRes)
{
	// Exercises Change #3: low-resolution (1.5 px/mod) PDF417 with wave warp + diagonal pen obstruction.
	const std::string payload = "REQ-99887766|PDF417-MATCHED-FILTER-WARP-AND-PEN-TEST-2026";
	MultiFormatWriter writer(BarcodeFormat::PDF417);
	writer.setMargin(0).setEccLevel(4);
	auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);

	// Render at 3x (3 px/mod, 9 px/row), apply smooth wave warp + diagonal pen stroke, then downsample 2x -> 1.5 px/mod
	int bw = 0, bh = 0;
	auto hi = RenderBitMatrixGray(bm, 3, 9, 36, 36, bw, bh);
	std::vector<uint8_t> warped(static_cast<size_t>(bw) * bh, 245);
	for (int y = 0; y < bh; ++y) {
		for (int x = 0; x < bw; ++x) {
			float sx = x + 2.2f * std::sin(2.0f * 3.14159f * float(y) / float(bh));
			float sy = y + 3.0f * std::sin(2.0f * 3.14159f * float(x) / float(bw));
			int ix = std::clamp(static_cast<int>(std::lround(sx)), 0, bw - 1);
			int iy = std::clamp(static_cast<int>(std::lround(sy)), 0, bh - 1);
			warped[static_cast<size_t>(y) * bw + x] = hi[static_cast<size_t>(iy) * bw + ix];
		}
	}
	// Draw a diagonal pen stroke across the middle of the PDF417
	for (int t = 0; t < bh; ++t) {
		int px = (bw * 3) / 10 + (t * bw) / (bh * 3);
		for (int dx = -2; dx <= 2; ++dx)
			if (px + dx >= 0 && px + dx < bw)
				warped[static_cast<size_t>(t) * bw + (px + dx)] = 15;
	}
	const int lw = bw / 2, lh = bh / 2;
	std::vector<uint8_t> lo(static_cast<size_t>(lw) * lh, 245);
	for (int y = 0; y < lh; ++y)
		for (int x = 0; x < lw; ++x) {
			int sum = warped[static_cast<size_t>(2 * y) * bw + 2 * x] + warped[static_cast<size_t>(2 * y) * bw + 2 * x + 1] +
					  warped[static_cast<size_t>(2 * y + 1) * bw + 2 * x] + warped[static_cast<size_t>(2 * y + 1) * bw + 2 * x + 1];
			lo[static_cast<size_t>(y) * lw + x] = static_cast<uint8_t>((sum + 2) / 4);
		}
	// Place onto a larger canvas so DetectAndReadDeskewedROIs runs
	const int cw = lw + 200, ch = lh + 200;
	std::vector<uint8_t> canvas(static_cast<size_t>(cw) * ch, 245);
	for (int y = 0; y < lh; ++y)
		std::copy_n(lo.data() + static_cast<size_t>(y) * lw, lw, canvas.data() + static_cast<size_t>(y + 100) * cw + 100);

	auto res = ReadBarcodes({canvas.data(), cw, ch, ImageFormat::Lum}, DefaultDocOptions());
	ASSERT_EQ(res.size(), 1u);
	EXPECT_EQ(res[0].format(), BarcodeFormat::PDF417);
	EXPECT_EQ(res[0].text(), payload);
}

TEST(BarcodeLocalizerTest, SmallLowResDataMatrix_Tilted150Dpi)
{
	// Exercises Change #4: tiny ~34x34 px Data Matrix at 45 deg on a 1240x1754 A4 page with surrounding text clutter.
	const std::string payload = "DM-150DPI-TEST-26";
	MultiFormatWriter writer(BarcodeFormat::DataMatrix);
	writer.setMargin(0);
	auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);

	// Render at 4x, rotate 45 deg, then downsample 2x -> ~2 px/module (~36x36 px total)
	int bw = 0, bh = 0;
	auto hi = RenderBitMatrixGray(bm, 4, 4, 24, 24, bw, bh);
	const int diag = static_cast<int>(std::ceil(std::hypot(bw, bh))) + 24;
	auto rotHi = RotateIntoCanvas(hi.data(), bw, bh, 45.0, diag, diag);
	const int lw = diag / 2, lh = diag / 2;

	const int W = 1240, H = 1754;
	std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);
	const int ox = 560, oy = 660;
	for (int y = 0; y < lh; ++y)
		for (int x = 0; x < lw; ++x) {
			int sum = rotHi[static_cast<size_t>(2 * y) * diag + 2 * x] + rotHi[static_cast<size_t>(2 * y) * diag + 2 * x + 1] +
					  rotHi[static_cast<size_t>(2 * y + 1) * diag + 2 * x] + rotHi[static_cast<size_t>(2 * y + 1) * diag + 2 * x + 1];
			page[static_cast<size_t>(oy + y) * W + (ox + x)] = static_cast<uint8_t>((sum + 2) / 4);
		}

	auto res = ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions());
	ASSERT_EQ(res.size(), 1u);
	EXPECT_EQ(res[0].format(), BarcodeFormat::DataMatrix);
	EXPECT_EQ(res[0].text(), payload);
}

TEST(BarcodeLocalizerTest, Inverted2DStickers_SmallDarkMargin_OnBrightA4)
{
	// Regression for dark-patch Pass-1 invert on large bright A4 pages:
	// 2D codes with tight 2-4 module dark margins must decode just like full-page invert.
	struct Case {
		BarcodeFormat fmt;
		int pageW, pageH, dpi;
		double modMm;
		int marginMods;
	};
	const Case cases[] = {
		{BarcodeFormat::DataMatrix, 2480, 3508, 300, 0.60, 2}, // exact failing example #1
		{BarcodeFormat::Aztec, 1240, 1754, 150, 0.60, 4},      // exact failing example #2
		{BarcodeFormat::Aztec, 1240, 1754, 150, 0.35, 2},      // even tighter 2-mod margin at 150 dpi
	};
	const std::string payload = "INV-2D-MARGIN-TEST";
	for (const auto& tc : cases) {
		MultiFormatWriter writer(tc.fmt);
		writer.setMargin(0);
		auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);
		const double modPx = tc.modMm * tc.dpi / 25.4;
		const double coreW = bm.width() * modPx;
		const double coreH = bm.height() * modPx;
		const double pad = tc.marginMods * modPx;
		const int sw = static_cast<int>(std::ceil(coreW + 2.0 * pad));
		const int sh = static_cast<int>(std::ceil(coreH + 2.0 * pad));

		std::vector<uint8_t> page(static_cast<size_t>(tc.pageW) * tc.pageH, 245);
		const int ox = (tc.pageW - sw) / 2;
		const int oy = (tc.pageH - sh) / 2;
		for (int y = 0; y < sh; ++y) {
			for (int x = 0; x < sw; ++x) {
				const double u = x - pad, v = y - pad;
				bool whiteMod = false;
				if (u >= 0.0 && u < coreW && v >= 0.0 && v < coreH) {
					int mx = std::clamp(static_cast<int>(u / modPx), 0, bm.width() - 1);
					int my = std::clamp(static_cast<int>(v / modPx), 0, bm.height() - 1);
					whiteMod = bm.get(mx, my);
				}
				page[static_cast<size_t>(oy + y) * tc.pageW + (ox + x)] = whiteMod ? 245 : 15;
			}
		}

		auto res = ReadBarcodes({page.data(), tc.pageW, tc.pageH, ImageFormat::Lum}, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u) << "Failed inverted 2D sticker: " << ToString(tc.fmt) << " dpi=" << tc.dpi
								  << " mod=" << tc.modMm << "mm margin=" << tc.marginMods;
		EXPECT_EQ(res[0].format(), tc.fmt);
		EXPECT_EQ(res[0].text(), payload);
		EXPECT_TRUE(res[0].isInverted());
	}
}

TEST(BarcodeLocalizerTest, Inverted1DSticker_10ModuleMargin_TiltedAndUpright)
{
	// Regression for IsLikelyInvertedSticker: 1D stickers with a 10-module dark margin
	// (where the inner 66% crop is nearly all bars at ~50% dark) must still invert and decode.
	const int W = 1654, H = 2339; // 200 dpi A4
	const double modPx = 0.42 * 200.0 / 25.4;
	const double barH = 10.0 * 200.0 / 25.4;
	const std::string payload = "PS26-7477";

	struct Case {
		BarcodeFormat fmt;
		double angleDeg;
	};
	const Case cases[] = {
		{BarcodeFormat::Code128, 0.0},
		{BarcodeFormat::Code128, 25.0},
		{BarcodeFormat::Code128, 45.0},
		{BarcodeFormat::Code128, 90.0},
		{BarcodeFormat::Code39, 30.0},
	};
	for (const auto& tc : cases) {
		MultiFormatWriter writer(tc.fmt);
		writer.setMargin(0);
		auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 1);
		const double coreW = bm.width() * modPx;
		const double pad = 10.0 * modPx;
		const double sw = coreW + 2.0 * pad;
		const double sh = barH + 2.0 * pad;

		std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);
		const double rad = tc.angleDeg * 3.14159265358979323846 / 180.0;
		const double ca = std::cos(rad), sa = std::sin(rad);
		const double cx = W * 0.5, cy = H * 0.5;
		const int diag = static_cast<int>(std::ceil(std::hypot(sw, sh))) / 2 + 6;
		for (int y = std::max(0, int(cy) - diag); y < std::min(H, int(cy) + diag); ++y) {
			for (int x = std::max(0, int(cx) - diag); x < std::min(W, int(cx) + diag); ++x) {
				double dx = x - cx, dy = y - cy;
				double sx = dx * ca + dy * sa + sw * 0.5;
				double sy = -dx * sa + dy * ca + sh * 0.5;
				if (sx >= 0.0 && sy >= 0.0 && sx < sw && sy < sh) {
					double u = sx - pad, v = sy - pad;
					bool whiteBar = false;
					if (u >= 0.0 && u < coreW && v >= 0.0 && v < barH)
						whiteBar = bm.get(std::clamp(static_cast<int>(u / modPx), 0, bm.width() - 1), 0);
					page[static_cast<size_t>(y) * W + x] = whiteBar ? 245 : 15;
				}
			}
		}

		auto res = ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u) << "Failed inverted 1D sticker: " << ToString(tc.fmt) << " angle=" << tc.angleDeg;
		EXPECT_EQ(res[0].format(), tc.fmt);
		EXPECT_EQ(res[0].text(), payload);
		EXPECT_TRUE(res[0].isInverted());
	}
}

TEST(BarcodeLocalizerTest, Inverted2DStickers_12PerBusyA4Page_AndGrey120Stickers)
{
	// Regression #1: dark-patch cap must not drop stickers on busy A4 pages with 12+ dark patches,
	// and medium-grey (lum=120) inverted stickers must also be detected.
	const int W = 1654, H = 2339; // 200 dpi A4
	std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);

	// Draw 10 large dark heading bars across the top/bottom to consume lower cap slots
	for (int b = 0; b < 10; ++b) {
		const int bx = 80 + (b % 2) * 760;
		const int by = 40 + (b / 2) * 56;
		for (int y = by; y < by + 36; ++y)
			for (int x = bx; x < bx + 680; ++x)
				page[static_cast<size_t>(y) * W + x] = ((x / 6) % 3 == 0 && y > by + 6 && y < by + 30) ? 235 : 30;
	}

	// Place 12 distinct inverted 2D stickers (QR, DataMatrix, Aztec; last 3 on grey=120 background!)
	const BarcodeFormat fmts[3] = {BarcodeFormat::QRCode, BarcodeFormat::DataMatrix, BarcodeFormat::Aztec};
	std::vector<std::string> expected;
	for (int i = 0; i < 12; ++i) {
		const BarcodeFormat fmt = fmts[i % 3];
		const std::string txt = "BUSY-INV-" + std::to_string(100 + i);
		expected.push_back(txt);
		MultiFormatWriter writer(fmt);
		writer.setMargin(0);
		auto bm = writer.encode(std::wstring(txt.begin(), txt.end()), 0, 0);
		const int modPx = 4;
		const int pad = 3 * modPx;
		const int sw = bm.width() * modPx + 2 * pad;
		const int sh = bm.height() * modPx + 2 * pad;
		const int ox = 140 + (i % 3) * 480;
		const int oy = 420 + (i / 3) * 440;
		const uint8_t bgLum = (i >= 9) ? 120 : 15; // test medium-grey (120) inverted stickers too!
		for (int y = 0; y < sh; ++y) {
			for (int x = 0; x < sw; ++x) {
				int u = x - pad, v = y - pad;
				bool whiteMod = false;
				if (u >= 0 && u < bm.width() * modPx && v >= 0 && v < bm.height() * modPx)
					whiteMod = bm.get(u / modPx, v / modPx);
				page[static_cast<size_t>(oy + y) * W + (ox + x)] = whiteMod ? 245 : bgLum;
			}
		}
	}

	auto res = ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions());
	int matched = 0;
	for (const auto& exp : expected) {
		bool found = false;
		for (const auto& r : res)
			if (r.text() == exp)
				found = true;
		EXPECT_TRUE(found) << "Missing inverted 2D sticker on busy A4 page: " << exp;
		if (found)
			++matched;
	}
	EXPECT_EQ(matched, 12);
}

TEST(BarcodeLocalizerTest, DarkPatch1DFallback_ExcludesDXFilmEdge)
{
	// Regression #2a: bold heading / DX-Film-Edge pattern inside a grey bar on a bright A4 page
	// must NOT produce a DXFilmEdge false positive from the pixel-inverted 1D dark-patch fallback.
	const int W = 1654, H = 2339;
	{
		// Construct a genuine 2-track DX Film Edge "20-10" symbol (23 modules wide: clock track + data track)
		const std::string clockBits = "11111010101010101010111"; // 5B 1W ... 3B (23 mods)
		const std::string dataBits  = "10101000101000101000101"; // start(10101) + 0 + 20(0010100) + 0 + 10(1010) + p(0) + 0 + stop(101)
		const int modPx = 4, trackH = 12, gapH = 8, pad = 20;
		const int sw = 23 * modPx + 2 * pad;
		const int sh = 2 * trackH + gapH + 2 * pad;

		// Sanity-check that the un-inverted DXFilmEdge symbol itself decodes as DXFilmEdge "20-10"
		std::vector<uint8_t> plain(static_cast<size_t>(sw) * sh, 240);
		for (int m = 0; m < 23; ++m) {
			if (clockBits[m] == '1')
				for (int y = pad; y < pad + trackH; ++y)
					for (int dx = 0; dx < modPx; ++dx)
						plain[static_cast<size_t>(y) * sw + (pad + m * modPx + dx)] = 15;
			if (dataBits[m] == '1')
				for (int y = pad + trackH + gapH; y < pad + 2 * trackH + gapH; ++y)
					for (int dx = 0; dx < modPx; ++dx)
						plain[static_cast<size_t>(y) * sw + (pad + m * modPx + dx)] = 15;
		}
		auto sanity = ReadBarcodes({plain.data(), sw, sh, ImageFormat::Lum}, DefaultDocOptions());
		ASSERT_EQ(sanity.size(), 1u);
		ASSERT_EQ(sanity[0].format(), BarcodeFormat::DXFilmEdge);
		ASSERT_EQ(sanity[0].text(), "20-10");

		// Now invert it onto a grey bar on a bright A4 page (mimicking p0156's grey heading bar)
		std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);
		const int ox = 330, oy = 120;
		for (int y = 0; y < sh; ++y)
			for (int x = 0; x < sw; ++x)
				page[static_cast<size_t>(oy + y) * W + (ox + x)] = (plain[static_cast<size_t>(y) * sw + x] < 128) ? 240 : 95;

		auto res = ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions());
		for (const auto& r : res)
			EXPECT_NE(r.format(), BarcodeFormat::DXFilmEdge) << "Unexpected DXFilmEdge false positive: " << r.text();
	}
}

TEST(BarcodeLocalizerTest, InvertedITFSticker_Tilted_NeverReturnsTruncatedNumber)
{
	const int W = 1240, H = 1000;
	uint32_t seed = 1;
	int right = 0, total = 0;
	for (double modPx : {2.5, 3.3, 5.0})
		for (double angle : {8.0, 12.0, 20.0, 30.0})
			for (int i = 0; i < 8; ++i) {
				std::string payload = i == 0 ? "4845848097" : i == 1 ? "9928201725" : "";
				while (payload.size() < 10) {
					seed = seed * 1664525u + 1013904223u;
					payload += char('0' + (seed >> 24) % 10);
				}
				MultiFormatWriter writer(BarcodeFormat::ITF);
				writer.setMargin(0);
				auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 1);
				std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);
				DrawInvertedSticker(page, W, H, bm, modPx, 26 * modPx, 10 * modPx, angle);

				++total;
				for (const auto& r : ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions())) {
					EXPECT_EQ(r.text(), payload) << "mod=" << modPx << " angle=" << angle;
					right += r.text() == payload;
				}
			}
	EXPECT_GE(right, total * 3 / 4);
}

TEST(BarcodeLocalizerTest, InvertedPDF417Sticker_OnBrightPage)
{
	const int W = 1240, H = 1000;
	const std::string payload = "REQ-123456789012345678901234567890";
	MultiFormatWriter writer(BarcodeFormat::PDF417);
	writer.setMargin(0);
	auto bm = writer.encode(std::wstring(payload.begin(), payload.end()), 0, 0);
	for (int margin : {2, 4, 10}) {
		std::vector<uint8_t> page(static_cast<size_t>(W) * H, 245);
		DrawInvertedSticker(page, W, H, bm, 3, 3, margin * 3, 0);
		auto res = ReadBarcodes({page.data(), W, H, ImageFormat::Lum}, DefaultDocOptions());
		ASSERT_EQ(res.size(), 1u) << "margin=" << margin;
		EXPECT_EQ(res[0].format(), BarcodeFormat::PDF417);
		EXPECT_EQ(res[0].text(), payload);
		EXPECT_TRUE(res[0].isInverted());
	}
}
