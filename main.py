import depthai as dai

from utils.arguments import initialize_argparser
from utils.host_stereo_sgbm import StereoSGBM
from utils.host_ssim import SSIM
from depthai_nodes.node import ApplyColormap
import cv2
import numpy as np
from time import perf_counter


RESOLUTION_SIZE = (640, 640)
BBOX_COORDINATES = [[290, 290], [300, 300]]

_, args = initialize_argparser()

# visualizer = dai.RemoteConnection(httpPort=8082)
device = dai.Device(dai.DeviceInfo(args.device)) if args.device else dai.Device()
with dai.Pipeline(device) as pipeline:
    mono_left = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    color_camera = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)

    left = mono_left.requestOutput(size=RESOLUTION_SIZE, type=dai.ImgFrame.Type.NV12, fps=20)
    right = mono_right.requestOutput(size=RESOLUTION_SIZE, type=dai.ImgFrame.Type.NV12, fps=20)
    rgb = color_camera.requestOutput(size=RESOLUTION_SIZE, type=dai.ImgFrame.Type.NV12, fps=20)

    cams = device.getConnectedCameras()
    depth_enabled = (
        dai.CameraBoardSocket.CAM_B in cams and dai.CameraBoardSocket.CAM_C in cams
    )
    if not depth_enabled:
        raise RuntimeError(
            "Unable to run this example on device without left & right cameras! (Available cameras: {})".format(
                cams
            )
        )

    calibObj = device.readCalibration()

    stereoSGBM = pipeline.create(StereoSGBM).build(
        monoLeftOut=left,
        monoRightOut=right,
        calibObj=calibObj,
        device=device,
        resolution=RESOLUTION_SIZE,
    )
    stereoSGBM.inputs["monoLeft"].setBlocking(False)
    stereoSGBM.inputs["monoLeft"].setMaxSize(2)
    stereoSGBM.inputs["monoRight"].setBlocking(False)
    stereoSGBM.inputs["monoRight"].setMaxSize(2)

    stereo = pipeline.create(dai.node.StereoDepth).build(
        left=left, right=right, presetMode=dai.node.StereoDepth.PresetMode.FAST_DENSITY
    )
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    stereo.setSubpixel(True)

    depth_parser = pipeline.create(ApplyColormap).build(stereo.disparity)
    depth_parser.setMaxValue(int(stereo.initialConfig.getMaxDisparity()))
    depth_parser.setColormap(cv2.COLORMAP_JET)

    ssim = pipeline.create(SSIM).build(
        disp_generated=stereo.disparity, disp_calculated=stereoSGBM.raw_disparity_out
    )
    ssim.setMaxGenDisparity(int(stereo.initialConfig.getMaxDisparity()))
    ssim.setMaxCalDisparity(int(stereoSGBM.max_disparity))

    # visualizer.addTopic("Left Cam", stereoSGBM.mono_left)
    # visualizer.addTopic("Right Cam", stereoSGBM.mono_right)
    # visualizer.addTopic("Rectified Left", stereoSGBM.rectified_left)
    # visualizer.addTopic("Rectified Right", stereoSGBM.rectified_right)

    # visualizer.addTopic("Depth generated", depth_parser.out, "depth")
    # visualizer.addTopic("Depth SGBM", stereoSGBM.disparity_out, "depth")
    # visualizer.addTopic("SSIM score", ssim.output, "depth")

    print("Pipeline created.")

    sync = pipeline.create(dai.node.Sync)
    sync.setRunOnHost(True) # Can also run on device
    stereo.depth.link(sync.inputs["depth"])
    stereo.disparity.link(sync.inputs["disparity"])
    rgb.link(sync.inputs["rgb"])

    depthQueue = stereo.depth.createOutputQueue()
    disparityQueue = stereo.disparity.createOutputQueue()
    rgbQueue = rgb.createOutputQueue()
    syncQueue = sync.out.createOutputQueue()

    pipeline.start()
    
    prev_time = perf_counter()
    while pipeline.isRunning():
        messageGroup : dai.MessageGroup = syncQueue.get()
        cvDisparity = messageGroup["disparity"].getCvFrame()
        cvDepthIn = messageGroup["depth"].getCvFrame()
        cvRgb = messageGroup["rgb"].getCvFrame()

        distance = np.median(cvDepthIn[BBOX_COORDINATES[0][0]:BBOX_COORDINATES[1][0], BBOX_COORDINATES[0][1]:BBOX_COORDINATES[1][1]])
        normalized_frame = (cvDisparity - cvDisparity.min()) / (cvDisparity.max() - cvDisparity.min())
        normalized_frame = cv2.putText(normalized_frame, str(distance), (300, 300), 0, 1, (255, 0, 0))
        normalized_frame = cv2.rectangle(normalized_frame, BBOX_COORDINATES[0], BBOX_COORDINATES[1], (255, 0, 0))
        normalized_frame_rgb = cv2.cvtColor(normalized_frame.astype(np.float32), cv2.COLOR_GRAY2BGR).astype(np.uint8)

        merged_frame = cv2.addWeighted(normalized_frame_rgb, 0.5, cvRgb, 0.5, 0)

        cv2.imshow("Merged", merged_frame)
        cv2.imshow("disparity", normalized_frame)
        cv2.imshow("RGB", cvRgb)
        key = cv2.waitKey(1)
        if key == ord("q"):
            print("Got q key from the remote connection!")
            break
        cur_time = perf_counter()
        print("FPS:", 1 / (cur_time - prev_time))
        prev_time = cur_time