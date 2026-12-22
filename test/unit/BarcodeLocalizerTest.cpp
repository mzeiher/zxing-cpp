/*
 * Copyright 2026
 */
// SPDX-License-Identifier: Apache-2.0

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

	// 2. 3x bicubic upscale with minLineCount=2 must NEVER return wrong text (e.g. "S26-74%0")
	{
		auto up3 = UpscaleBicubic(img.data(), w, h, 3);
		ImageView iv(up3.data(), w * 3, h * 3, ImageFormat::Lum);
		auto res = ReadBarcodes(iv, DefaultDocOptions());
		for (const auto& r : res) {
			EXPECT_EQ(r.text(), "PS26-7440");
		}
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
