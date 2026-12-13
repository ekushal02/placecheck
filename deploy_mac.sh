#!/usr/bin/env bash
# Run from the Mac after stopping older PlaceCheck processes on the Jetson.
set -eu
cd "$(dirname "$0")"
host="jetson@${1:?Supply the Jetson IP, for example bash deploy_mac.sh 10.200.149.222}"
for f in placecheck_s.pt yolov8s.pt yolov8n.pt frontend/models.py data/coco/000000463527.jpg; do
    test -f "$f" || { echo "Missing $f. Use the extracted project package."; exit 1; }
done
# Keep the previous demo and its SQLite history intact.
remote=Desktop/jetson_labs/placecheck_trained
ssh "$host" "mkdir -p $remote/data/coco"
scp -r frontend backend .streamlit run_jetson.sh placecheck_s.pt yolov8s.pt yolov8n.pt "$host:$remote/"
scp data/coco/000000463527.jpg "$host:$remote/data/coco/"
echo 'Keep this terminal open. Browse to http://localhost:8510 after Streamlit starts.'
ssh -t -o ExitOnForwardFailure=yes -L 8510:127.0.0.1:8510 "$host" \
 'docker start jetson_labs_dev && docker exec -it -w /home/jetson_labs/placecheck_trained jetson_labs_dev bash -c "source /root/miniconda3/etc/profile.d/conda.sh && conda activate yolo_gpu && bash run_jetson.sh"'
