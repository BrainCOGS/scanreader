""" Tests for reading boolean ScanImage header fields.

ScanImage writes MATLAB logicals either as true/false or as 1/0, depending on the
version and on how the property was set. We have ScanImage 2022.1 files with
`SI.hRoiManager.mroiEnable = true` and others with `SI.hRoiManager.mroiEnable = 1`.
Every boolean field must accept both forms. These tests write small synthetic
ScanImage TIFFs, so they need no data files.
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

NUM_FRAMES = 3
ROI_HEIGHT, ROI_WIDTH = 8, 16
NUM_FLY_TO_LINES = 2  # ceil(flytoTimePerScanfield / seconds_per_line)


def make_header(version, bools, multiroi=False, slow_stack=False):
    """ ScanImage header (TIFF Software tag) with the fields scanreader reads.

    Args:
        version: '2023' for the 2023 field names, anything older for the legacy ones.
        bools: 'logical' to write booleans as true/false, 'numeric' for 1/0.
    """
    def logical(value):
        if bools == 'numeric':
            return '1' if value else '0'
        return 'true' if value else 'false'

    lines = ['SI.VERSION_MAJOR = {}'.format(version),
             'SI.VERSION_MINOR = 1',
             'SI.hChannels.channelSave = 1',
             'SI.hFastZ.enable = {}'.format(logical(not slow_stack)),
             'SI.hRoiManager.mroiEnable = {}'.format(logical(multiroi)),
             'SI.hStackManager.zs = {}'.format('0' if multiroi else '[10 50]'),
             'SI.hStackManager.framesPerSlice = {}'.format(NUM_FRAMES if slow_stack else 1),
             'SI.hScan2D.bidirectional = {}'.format(logical(True)),
             'SI.hScan2D.scannerFrequency = 7935.9',
             'SI.hScan2D.scannerType = \'RG\'',
             'SI.hScan2D.fillFractionSpatial = 0.9',
             'SI.hScan2D.fillFractionTemporal = 0.7',
             'SI.hScan2D.logAverageFactor = 1',
             'SI.hScan2D.flytoTimePerScanfield = 0.0001',
             'SI.hScan2D.flybackTimePerFrame = 0.001',
             'SI.hRoiManager.linePeriod = 0.0001',
             'SI.hRoiManager.scanVolumeRate = 10',
             'SI.hRoiManager.scanZoomFactor = 1',
             'SI.hRoiManager.scanAngleMultiplierFast = 1',
             'SI.hRoiManager.scanAngleMultiplierSlow = 1',
             'SI.hRoiManager.imagingFovUm = [-300 -300;300 -300;300 300;-300 300]',
             'SI.objectiveResolution = 15']
    if version == '2023':
        lines += ['SI.hStackManager.numVolumes = 50',
                  'SI.hStackManager.stackMode = \'{}\''.format('slow' if slow_stack else 'fast'),
                  'SI.hStackManager.stackActuator = \'fastZ\'',
                  'SI.hMotors.samplePosition = [1 2 3]']
    else:
        lines += ['SI.hFastZ.numVolumes = 50',
                  'SI.hStackManager.slowStackWithFastZ = {}'.format(logical(False)),
                  'SI.hMotors.motorPosition = [1 2 3]']
    return '\n'.join(lines)


def make_roi_infos():
    """ Two side-by-side ROIs, each a single scanfield present at every depth."""
    def roi(x):
        return {'zs': 0, 'discretePlaneMode': 0,
                'scanfields': {'pixelResolutionXY': [ROI_WIDTH, ROI_HEIGHT],
                               'centerXY': [x, 0], 'sizeXY': [2, 1]}}
    return [roi(-1), roi(1)]


def write_scan(filename, header, multiroi=False):
    """ Write a synthetic ScanImage TIFF. Pixel values are the page index."""
    if multiroi:
        num_pages, height, width = NUM_FRAMES, 2 * ROI_HEIGHT + NUM_FLY_TO_LINES, ROI_WIDTH
        roi_groups = {'RoiGroups': {'imagingRoiGroup': {'rois': make_roi_infos()}}}
        extratags = [(315, 's', 0, json.dumps(roi_groups), True)]  # Artist
    else:
        num_pages, height, width = 2 * NUM_FRAMES, 4, 6  # 2 depths
        extratags = []
    data = np.broadcast_to(np.arange(num_pages, dtype=np.int16)[:, None, None],
                           (num_pages, height, width))
    tifffile.imwrite(filename, np.ascontiguousarray(data), photometric='minisblack',
                     description='frameNumbers = 1', software=header, metadata=None,
                     extratags=extratags)


class HeaderBoolTest(unittest.TestCase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp_dir)
        self.num_files = 0

    def read(self, header, multiroi=False):
        self.num_files += 1
        filename = path.join(self.tmp_dir, 'scan_{}.tif'.format(self.num_files))
        write_scan(filename, header, multiroi=multiroi)
        scan = scanreader.read_scan(filename)
        self.addCleanup(delattr, scan, 'tiff_files')  # closes the open TiffFiles
        return scan

    def test_header_bool(self):
        for value, expected in [('1', True), ('true', True), ('0', False),
                                ('false', False), ('true  ', True), ('[]', None)]:
            with self.subTest(value=value):
                header = 'SI.hRoiManager.mroiEnable = {}\nSI.objectiveResolution = 15'.format(value)
                self.assertIs(utils.header_bool(header, 'hRoiManager.mroiEnable'), expected)
        self.assertIsNone(utils.header_bool('SI.objectiveResolution = 15',
                                            'hRoiManager.mroiEnable'))
        self.assertIsNone(utils.header_bool('', 'hRoiManager.mroiEnable'))

    def test_multiroi(self):
        for bools in ['logical', 'numeric']:
            with self.subTest(bools=bools):
                header = make_header('2023', bools, multiroi=True)
                self.assertIs(core.is_scan_multiROI(header), True)
                scan = self.read(header, multiroi=True)
                self.assertIsInstance(scan, scans.ScanMultiROIPost2023)
                self.assertIs(scan.is_multiROI, True)
                self.assertEqual(scan.num_rois, 2)
                self.assertEqual(scan.field_heights, [ROI_HEIGHT, ROI_HEIGHT])

    def test_multiroi_legacy_header(self):
        # Legacy multiROI scans read RoiGroups from tifffile's scanimage_metadata,
        # which a synthetic file does not have, so feed the ROIs in directly.
        for bools in ['logical', 'numeric']:
            with self.subTest(bools=bools):
                with unittest.mock.patch.object(scans.ScanMultiROI, '_read_roi_infos',
                                                return_value=make_roi_infos()):
                    scan = self.read(make_header('2020', bools, multiroi=True),
                                     multiroi=True)
                self.assertIs(type(scan), scans.ScanMultiROI)

    def test_single_roi(self):
        for version in ['2020', '2023']:
            for bools in ['logical', 'numeric']:
                with self.subTest(version=version, bools=bools):
                    header = make_header(version, bools)
                    self.assertIs(core.is_scan_multiROI(header), False)
                    scan = self.read(header)
                    self.assertIs(scan.is_multiROI, False)
                    self.assertIs(scan.is_bidirectional, True)
                    self.assertIs(scan.is_slow_stack, False)
                    self.assertIs(scan.is_slow_stack_with_fastZ, False)

    def test_slow_stack(self):
        for version in ['2020', '2023']:
            for bools in ['logical', 'numeric']:
                with self.subTest(version=version, bools=bools):
                    scan = self.read(make_header(version, bools, slow_stack=True))
                    self.assertIs(scan.is_slow_stack, True)
                    self.assertEqual(scan.num_requested_frames, NUM_FRAMES)

    def test_missing_fields(self):
        self.assertIsNone(core.is_scan_multiROI('SI.VERSION_MAJOR = 2020'))
        header = '\n'.join(line for line in make_header('2020', 'logical').splitlines()
                           if 'bidirectional' not in line and 'mroiEnable' not in line)
        scan = self.read(header)
        self.assertIs(scan.is_multiROI, False)
        self.assertIs(scan.is_bidirectional, False)


if __name__ == '__main__':
    unittest.main()
