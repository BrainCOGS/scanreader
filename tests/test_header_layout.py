"""Tests for picking the scan class from the header layout.

ScanImage 2021 and 2022 already write the field names that NewerScanPost2023 reads
(hMotors.samplePosition, hStackManager.numVolumes, stackMode/stackActuator), so the
scan class can not be chosen from VERSION_MAJOR alone. These tests write small
synthetic ScanImage TIFFs, so they need no data files.
"""

import json
import shutil
import tempfile
import unittest
import unittest.mock
from os import path

import numpy as np
import tifffile

import scanreader
from scanreader import core, scans, utils
from scanreader.exceptions import ScanImageVersionError

NUM_FRAMES = 3
ROI_HEIGHT, ROI_WIDTH = 8, 16
NUM_FLY_TO_LINES = (
    2  # ceil(flytoTimePerScanfield / seconds_per_line), even when bidirectional
)


def make_header(
    version,
    layout,
    multiroi=False,
    slow_stack=False,
    num_volumes="50",
    position="[1 2 3]",
    bools=None,
):
    """ScanImage header (TIFF Software tag) with the fields scanreader reads.

    Args:
        layout: 'legacy' (hFastZ.numVolumes, hMotors.motorPosition) or 'post2023'
            (hStackManager.numVolumes, hMotors.samplePosition), or 'none' for neither.
        position: Value of motorPosition/samplePosition; None leaves it out.
        bools: How booleans are written: 'logical' (true/false), 'numeric' (1/0), or
            None for the mix ScanImage commonly writes (mroiEnable as 1/0, the rest
            as true/false).
    """

    def logical(value, numeric_by_default=False):
        if bools == "numeric" or (bools is None and numeric_by_default):
            return "1" if value else "0"
        return "true" if value else "false"

    lines = [
        f"SI.VERSION_MAJOR = {version}",
        "SI.VERSION_MINOR = 1",
        "SI.hChannels.channelSave = 1",
        f"SI.hFastZ.enable = {logical(not slow_stack)}",
        f"SI.hRoiManager.mroiEnable = {logical(multiroi, numeric_by_default=True)}",
        "SI.hStackManager.zs = {}".format("0" if multiroi else "[10 50]"),
        f"SI.hStackManager.framesPerSlice = {NUM_FRAMES if slow_stack else 1}",
        f"SI.hScan2D.bidirectional = {logical(True)}",
        "SI.hScan2D.scannerFrequency = 7935.9",
        "SI.hScan2D.scannerType = 'RG'",
        "SI.hScan2D.fillFractionSpatial = 0.9",
        "SI.hScan2D.fillFractionTemporal = 0.7",
        "SI.hScan2D.logAverageFactor = 1",
        "SI.hScan2D.flytoTimePerScanfield = 0.0001",
        "SI.hScan2D.flybackTimePerFrame = 0.001",
        "SI.hRoiManager.linePeriod = 0.0001",
        "SI.hRoiManager.scanVolumeRate = 10",
        "SI.hRoiManager.scanZoomFactor = 1",
        "SI.hRoiManager.scanAngleMultiplierFast = 1",
        "SI.hRoiManager.scanAngleMultiplierSlow = 1",
        "SI.hRoiManager.imagingFovUm = [-300 -300;300 -300;300 300;-300 300]",
        "SI.objectiveResolution = 15",
    ]
    if layout == "legacy":
        lines += [
            f"SI.hFastZ.numVolumes = {num_volumes}",
            f"SI.hStackManager.slowStackWithFastZ = {logical(False)}",
        ]
        if position is not None:
            lines.append(f"SI.hMotors.motorPosition = {position}")
    elif layout == "post2023":
        lines += [
            f"SI.hStackManager.numVolumes = {num_volumes}",
            "SI.hStackManager.stackMode = '{}'".format(
                "slow" if slow_stack else "fast"
            ),
            "SI.hStackManager.stackActuator = 'fastZ'",
        ]
        if position is not None:
            lines.append(f"SI.hMotors.samplePosition = {position}")
    elif layout != "none":
        raise ValueError(layout)
    return "\n".join(lines)


def make_roi_groups():
    """Two side-by-side ROIs, each a single scanfield present at every depth."""

    def roi(x):
        return {
            "zs": 0,
            "discretePlaneMode": 0,
            "scanfields": {
                "pixelResolutionXY": [ROI_WIDTH, ROI_HEIGHT],
                "centerXY": [x, 0],
                "sizeXY": [2, 1],
            },
        }

    return {"RoiGroups": {"imagingRoiGroup": {"rois": [roi(-1), roi(1)]}}}


def write_scan(filename, header, multiroi=False):
    """Write a synthetic ScanImage TIFF. Pixel values are the page index."""
    if multiroi:
        num_pages, height, width = (
            NUM_FRAMES,
            2 * ROI_HEIGHT + NUM_FLY_TO_LINES,
            ROI_WIDTH,
        )
        extratags = [(315, "s", 0, json.dumps(make_roi_groups()), True)]  # Artist
    else:
        num_pages, height, width = 2 * NUM_FRAMES, 4, 6  # 2 depths
        extratags = []
    data = np.broadcast_to(
        np.arange(num_pages, dtype=np.int16)[:, None, None], (num_pages, height, width)
    )
    tifffile.imwrite(
        filename,
        np.ascontiguousarray(data),
        photometric="minisblack",
        description="frameNumbers = 1",
        software=header,
        metadata=None,
        extratags=extratags,
    )


class SyntheticScanTestCase(unittest.TestCase):
    """Writes synthetic scans to a temporary folder and reads them back."""

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir)
        self.num_files = 0

    def read(self, header, multiroi=False):
        self.num_files += 1
        filename = path.join(self.tmp_dir, f"scan_{self.num_files}.tif")
        write_scan(filename, header, multiroi=multiroi)
        scan = scanreader.read_scan(filename)
        self.addCleanup(delattr, scan, "tiff_files")  # closes the open TiffFiles
        return scan


class HeaderLayoutTest(SyntheticScanTestCase):
    def test_uses_post2023_header(self):
        self.assertTrue(core.uses_post2023_header(make_header("2022", "post2023")))
        self.assertTrue(
            core.uses_post2023_header(make_header("2022", "post2023", position=None))
        )
        self.assertFalse(core.uses_post2023_header(make_header("2021", "legacy")))
        self.assertFalse(core.uses_post2023_header(make_header("2021", "none")))
        self.assertFalse(core.uses_post2023_header(""))

    def test_post2023_layout_before_2023(self):
        for version in ["2021", "2022", "2023"]:
            with self.subTest(version=version):
                scan = self.read(make_header(version, "post2023"))
                self.assertIsInstance(scan, scans.NewerScanPost2023)
                self.assertEqual(scan.version, version)
                self.assertEqual(scan.num_requested_frames, 50)
                self.assertEqual(scan.motor_position_at_zero, [1, 2, 3])
                self.assertIsNone(scan.initial_secondary_z)
                self.assertIs(scan.is_slow_stack_with_fastZ, False)
                self.assertEqual(scan.num_fields, 2)
                self.assertEqual(scan.num_frames, NUM_FRAMES)
                self.assertEqual(scan.shape, (2, 4, 6, 1, NUM_FRAMES))
                self.assertEqual(scan[1, 0, 0, 0, 2], 5)  # depth 1 of frame 2 is page 5

    def test_legacy_layout(self):
        for version in ["2020", "2021", "2022"]:
            with self.subTest(version=version):
                scan = self.read(make_header(version, "legacy"))
                self.assertNotIsInstance(scan, scans.NewerScanPost2023)
                self.assertEqual(scan.num_requested_frames, 50)
                self.assertEqual(scan.motor_position_at_zero, [1, 2, 3])
                self.assertIs(scan.is_slow_stack_with_fastZ, False)
                self.assertEqual(scan.shape, (2, 4, 6, 1, NUM_FRAMES))

    def test_post2023_layout_corner_cases(self):
        scan = self.read(
            make_header("2022", "post2023", num_volumes="Inf", position="[0 0 0 -25.5]")
        )
        self.assertEqual(scan.num_requested_frames, int(1e9))
        self.assertEqual(scan.motor_position_at_zero, [0, 0, 0])
        self.assertEqual(scan.initial_secondary_z, -25.5)

        scan = self.read(make_header("2022", "post2023", position=None))
        self.assertIsInstance(scan, scans.NewerScanPost2023)
        self.assertIsNone(scan.motor_position_at_zero)
        self.assertIsNone(scan.initial_secondary_z)

        # slow stacks read framesPerSlice in both layouts
        scan = self.read(make_header("2022", "post2023", slow_stack=True))
        self.assertEqual(scan.num_requested_frames, NUM_FRAMES)
        self.assertIs(scan.is_slow_stack_with_fastZ, True)

    def test_no_layout_fields_keeps_version_class(self):
        scan = self.read(make_header("2022", "none"))
        self.assertNotIsInstance(scan, scans.NewerScanPost2023)
        self.assertIsNone(scan.num_requested_frames)
        self.assertIsNone(scan.motor_position_at_zero)

    def test_multiroi_post2023_layout_before_2023(self):
        for version in ["2021", "2022", "2023"]:
            with self.subTest(version=version):
                scan = self.read(
                    make_header(version, "post2023", multiroi=True), multiroi=True
                )
                self.assertIsInstance(scan, scans.ScanMultiROIPost2023)
                self.assertEqual(scan.num_requested_frames, 50)
                self.assertEqual(scan.motor_position_at_zero, [1, 2, 3])
                self.assertEqual(scan.num_rois, 2)
                self.assertEqual(scan.field_heights, [ROI_HEIGHT, ROI_HEIGHT])
                self.assertEqual(scan[1].shape, (ROI_HEIGHT, ROI_WIDTH, 1, NUM_FRAMES))
                self.assertEqual(scan[1][0, 0, 0, 2], 2)

    def test_multiroi_legacy_layout(self):
        # Legacy multiROI scans read RoiGroups from tifffile's scanimage_metadata,
        # which a synthetic file does not have, so feed the ROIs in directly.
        roi_infos = make_roi_groups()["RoiGroups"]["imagingRoiGroup"]["rois"]
        with unittest.mock.patch.object(
            scans.ScanMultiROI, "_read_roi_infos", return_value=roi_infos
        ):
            scan = self.read(
                make_header("2021", "legacy", multiroi=True), multiroi=True
            )
        self.assertIs(type(scan), scans.ScanMultiROI)
        self.assertEqual(scan.motor_position_at_zero, [1, 2, 3])

    def test_unknown_version_still_rejected(self):
        with self.assertRaises(ScanImageVersionError):
            self.read(make_header("2099", "post2023"))


class HeaderBooleanTest(SyntheticScanTestCase):
    """ScanImage writes MATLAB logicals as true/false or as 1/0, depending on the
    version and on how the property was set (both forms are in our 2022.1 data:
    mroiEnable = true and mroiEnable = 1). Every boolean field must accept both.

    Regression: a 2022.1 multiROI scan with mroiEnable = true was read as a single
    ROI scan, and image_height_in_microns then failed on the empty imagingFovUm.
    """

    def test_header_bool(self):
        for value, expected in [
            ("1", True),
            ("true", True),
            ("0", False),
            ("false", False),
            ("true  ", True),
            ("[]", None),
        ]:
            with self.subTest(value=value):
                header = (
                    f"SI.hRoiManager.mroiEnable = {value}\nSI.objectiveResolution = 15"
                )
                self.assertIs(
                    utils.header_bool(header, "hRoiManager.mroiEnable"), expected
                )
        self.assertIsNone(
            utils.header_bool("SI.objectiveResolution = 15", "hRoiManager.mroiEnable")
        )
        self.assertIsNone(utils.header_bool("", "hRoiManager.mroiEnable"))

    def test_multiroi_logical_true(self):
        for bools in ["logical", "numeric"]:
            with self.subTest(bools=bools):
                header = make_header("2022", "post2023", multiroi=True, bools=bools)
                self.assertIs(core.is_scan_multiROI(header), True)
                scan = self.read(header, multiroi=True)
                self.assertIsInstance(scan, scans.ScanMultiROIPost2023)
                self.assertIs(scan.is_multiROI, True)
                self.assertEqual(scan.num_rois, 2)
                self.assertEqual(scan.field_heights, [ROI_HEIGHT, ROI_HEIGHT])

    def test_multiroi_legacy_layout_logical_true(self):
        roi_infos = make_roi_groups()["RoiGroups"]["imagingRoiGroup"]["rois"]
        with unittest.mock.patch.object(
            scans.ScanMultiROI, "_read_roi_infos", return_value=roi_infos
        ):
            scan = self.read(
                make_header("2021", "legacy", multiroi=True, bools="logical"),
                multiroi=True,
            )
        self.assertIs(type(scan), scans.ScanMultiROI)

    def test_single_roi(self):
        for bools in ["logical", "numeric"]:
            with self.subTest(bools=bools):
                header = make_header("2022", "post2023", bools=bools)
                self.assertIs(core.is_scan_multiROI(header), False)
                scan = self.read(header)
                self.assertIs(type(scan), scans.Scan2023)
                self.assertIs(scan.is_multiROI, False)
                self.assertIs(scan.is_bidirectional, True)
                self.assertIs(scan.is_slow_stack, False)

    def test_slow_stack(self):
        for bools in ["logical", "numeric"]:
            for layout in ["legacy", "post2023"]:
                with self.subTest(bools=bools, layout=layout):
                    scan = self.read(
                        make_header("2022", layout, slow_stack=True, bools=bools)
                    )
                    self.assertIs(scan.is_slow_stack, True)
                    self.assertEqual(scan.num_requested_frames, NUM_FRAMES)

    def test_legacy_slow_stack_with_fast_z(self):
        for bools in ["logical", "numeric"]:
            with self.subTest(bools=bools):
                scan = self.read(make_header("2021", "legacy", bools=bools))
                self.assertIs(scan.is_slow_stack_with_fastZ, False)

    def test_missing_fields(self):
        self.assertIsNone(core.is_scan_multiROI("SI.VERSION_MAJOR = 2022"))
        header = "\n".join(
            line
            for line in make_header("2022", "legacy").splitlines()
            if "bidirectional" not in line and "mroiEnable" not in line
        )
        scan = self.read(header)
        self.assertIs(scan.is_multiROI, False)
        self.assertIs(scan.is_bidirectional, False)


if __name__ == "__main__":
    unittest.main()
