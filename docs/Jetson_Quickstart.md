# Run PlaceCheck with a USB webcam on the Jetson
Hardware assumption: a USB webcam exposed as a Linux video capture device. A CSI ribbon camera may require a different capture pipeline.

1. Connect power, the USB webcam, and the Mac-to-Jetson USB data cable. On the Mac run `ls /dev/cu.usbmodem*`. Open the listed device with `screen /dev/cu.usbmodem… 115200` (replace the full device name). Press Enter and log in as jetson.
2. At the Jetson prompt run `ip -br addr`, `hostname -I` and `ls -l /dev/video*`. Use today's Wi-Fi or Ethernet address reachable from the Mac. If a video device is missing, reconnect the webcam before starting Docker. If available, `v4l2-ctl --list-devices` groups video nodes by camera. The class container expects /dev/video0 at startup.
3. Open a second **Mac** terminal in the extracted project directory containing frontend, backend and yolov8n.pt. Replace the sample IP placeholder:
```bash
JETSON_IP=YOUR_CURRENT_JETSON_IP
nc -vz -G 3 "$JETSON_IP" 22
ssh "jetson@$JETSON_IP" 'mkdir -p ~/Desktop/jetson_labs/placecheck/data/coco'
scp -r frontend backend .streamlit yolov8n.pt "jetson@$JETSON_IP:~/Desktop/jetson_labs/placecheck/"
scp data/coco/000000463527.jpg "jetson@$JETSON_IP:~/Desktop/jetson_labs/placecheck/data/coco/"
ssh -o ExitOnForwardFailure=yes -L 8502:127.0.0.1:8501 "jetson@$JETSON_IP"
```
If SSH is refused, check `sudo systemctl status ssh` on the Jetson serial console and start it with `sudo systemctl enable --now ssh` if needed. For a timeout, confirm the address and use a mutually reachable network. Visitor Wi-Fi may isolate devices. The USB bridge address 192.168.55.1 is an option only if the Mac can reach it.
4. In the **Jetson SSH shell**, inspect the course container:
```bash
docker start jetson_labs_dev
docker inspect -f '{{.HostConfig.NetworkMode}}' jetson_labs_dev
docker inspect -f '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' jetson_labs_dev
docker exec -it jetson_labs_dev /bin/bash
```
The tunnel above assumes the course's host-network setup. For a bridged container, use an existing published port forwarding to container port 8501 and bind Streamlit to 0.0.0.0 inside that container. If no port is published, use the course host-network configuration.
5. **Inside Docker**, activate the working environment and enter the project. Use the container destination shown for /home/jetson/Desktop/jetson_labs in step 4, followed by /placecheck.
```bash
conda activate yolo_gpu
cd /YOUR_CONTAINER_MOUNT/placecheck
ls frontend/app.py yolov8n.pt
ls -l /dev/video*
python -c "import torch,cv2; from ultralytics import YOLO; print('CUDA available:', torch.cuda.is_available())"
python -m streamlit version
```
If Conda activation is unavailable, run `source "$(conda info --base)/etc/profile.d/conda.sh"` first. If Streamlit is absent or lacks the UI controls, install `python -m pip install 'streamlit>=1.45,<2'` in this environment. Preserve the course's NVIDIA PyTorch installation. If the host camera exists but no camera appears inside Docker, the course container must expose the correct video node. Close other camera applications before capturing.
6. **Inside Docker**, start PlaceCheck. Use index 0 for /dev/video0 or the actual capture node's number. Keep this shell open.
```bash
PLACECHECK_CAMERA_INDEX=0 PYTHONPATH=. python -m streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```
7. On the **Mac**, open http://localhost:8502. Select Station USB camera → Take station photo. Inspect the preview, check the visibility box if appropriate, then click Check this setting. Expand Inspection details to see the actual inference device. A cuda device indicates GPU inference. Move an item, take another station photo, and repeat. Save inspection CSV for evidence. Jupyter is optional. Stop Streamlit with Ctrl+C.
