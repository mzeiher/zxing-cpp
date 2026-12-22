/*
 * Copyright 2026
 */
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "Barcode.h"
#include "ImageView.h"
#include "ReaderOptions.h"

namespace ZXing {

class MultiFormatReader;

/**
 * Coarse-to-fine structure-tensor ROI localizer + exact deskew & ROI enhancement fallback.
 *
 * Detects arbitrarily tilted (0..360 deg), tinted/shaded, partially blurred, and wrinkled
 * 1D/2D barcode candidates on grayscale luminance images, crops & deskews each tight ROI,
 * decodes using the existing readers (plus targeted ROI-only fallbacks), and maps symbol
 * positions back to full-image coordinates.
 */
Barcodes DetectAndReadDeskewedROIs(const ImageView& lumIv, const ReaderOptions& opts,
								   const MultiFormatReader& reader, const Barcodes& existing,
								   int maxAdditionalSymbols);

/**
 * Oriented geometric overlap test for two barcode positions.
 * Distinguishes overlapping detections of the same symbol from nearby stacked tilted labels.
 */
bool BarcodesAtSameLocation(const Position& a, const Position& b);

/**
 * Deduplicates agreeing detections and resolves conflicting texts at the same physical location:
 * drops both conflicting readings unless one has clearly stronger evidence.
 */
void ResolveLocationConflicts(Barcodes& list);

} // namespace ZXing
