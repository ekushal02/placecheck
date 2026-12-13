# Jetson setup for the live dashboard

Use the course container with host networking and the shared directory mapped from /home/jetson/Desktop/jetson_labs to /home/jetson_labs. Connect the USB webcam before starting Docker.

## Mac terminal in the placecheck folder

For the trained edition, use the extracted package with all three checkpoints. The automatic deployment script uses a separate placecheck_trained directory. The manual commands below update the original placecheck directory instead. Run the copy commands after stopping any previous PlaceCheck session. The theme lives in the tracked `.streamlit` folder.
Use the current Jetson IP. If needed, open the USB serial port with `screen /dev/cu.usbmodem… 115200`, log in and run `ip -br addr`. The address from the previous demo may have changed.

```bash
JETSON_IP=YOUR_CURRENT_IP
ssh "jetson@$JETSON_IP" 'mkdir -p ~/Desktop/jetson_labs/placecheck/data/coco'
scp -r backend frontend .streamlit run_jetson.sh yolov8n.pt yolov8s.pt placecheck_s.pt "jetson@$JETSON_IP:~/Desktop/jetson_labs/placecheck/"
scp data/coco/000000463527.jpg "jetson@$JETSON_IP:~/Desktop/jetson_labs/placecheck/data/coco/"
ssh -o ExitOnForwardFailure=yes -L 8510:127.0.0.1:8510 "jetson@$JETSON_IP"
```

## Jetson SSH terminal
Stop any earlier PlaceCheck server that owns the camera or port. Check that /dev/video0 is present.

```bash
ls -l /dev/video*
docker start jetson_labs_dev
docker exec -it jetson_labs_dev /bin/bash
```

## Inside Docker
Use the existing course environment with its installed PyTorch, OpenCV, Ultralytics and Streamlit. Preserve the NVIDIA builds.

```bash
conda activate yolo_gpu
cd /home/jetson_labs/placecheck
bash run_jetson.sh
```

On the Mac open http://localhost:8510 and choose Live table monitor. Start monitoring and watch for settled counts. Stop the monitor before opening the single-photo USB preview. A blank camera may indicate a second browser session using the webcam or an incorrect device index. To switch to /dev/video1, restart with `PLACECHECK_CAMERA_INDEX=1 bash run_jetson.sh` if that node returns frames.

For a demo, show the initial baseline, move one spoon, wait for a shift, remove it and wait for a removal. Return the spoon, then ask how many spoons moved in the last 10 minutes. Save the CSV. Report any missed events as observed.
