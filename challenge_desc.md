Core Objective 

Object Detection with Jetson Nano for 10 Cameras
The Jetson Nano board must return structured metadata for each detected vehicle:

- Car attributes: Color, Type, Brand, Model 

 

Optional / Bonus Features 

- Vehicle speed estimation
- Track which camera a vehicle passed through, and at what time
- Accident detection
- Traffic congestion detection
- Anomaly/unusual event detection
- Vision: think "God's Eye" surveillance system from Fast & Furious

 

Hardware 

- 2x Jetson Nano boards
- Note: 1 Jetson Nano cannot handle all 10 streams alone → workload must be split across both boards

 

Camera & Video Input 

- 10 cameras** streaming via RTSP
- Footage provided: 4 hours × 10 cameras 
- At least one camera faces the **main road outside the building → use this for traffic congestion analysis 
- Camera angle matters (affects detection accuracy) 
- Recommended input size: 640px, 10 FPS 




Image Pre-processing / Calibration 

- Color calibration across all cameras so colors are consistent (use reference points) 
- Noise filtering 
- Frame differencing is suggested as a useful tip 
- Early morning weather/lighting conditions are a factor

 

Vehicle & Color Scope 

Vehicle types: Cars, Buses, Motorcycles, Trucks 
Colors include: Gray, Dark Gray, and other similar/muted tones 

- Color palette exists but is not perfectly accurate — needs improvement
- A color detection system is in place but not precise enough yet

 

Dataset Considerations 

- Vehicles in the footage are models sold in Thailand
- Some international datasets may not include Thai-market vehicles 
- May need to add local data and retrain the model 
- No annotations provided — must handle this yourself 




System Architecture Notes 

- Work must be split between 2 Jetson Nanos (one per group of cameras) 
- Can detect: pass-through, entry, and exit events 
- Metadata/logs should be as rich and varied as possible 
- SQL queries can be used to answer questions from the log data 
- NLP/LLM integration is allowed and encouraged (not required), and can be used to extend metadata analysis 
- Re-ID (vehicle re-identification across cameras) is optional but worth exploring 
- Connected to Tessaban Nakhon Rangsit (Rangsit City Municipality) — RTSP streaming test is available 

 

Logging & Output 

- Rich structured logs from Jetson → the more data returned, the better
- Logs should be queryable (SQL)
- Average vehicle speed is a great bonus metric 
- Deliverable: 2-hour streaming session** across 10 cameras → save logs → present in a notebook 

---

Judging Criteria 

1. Performance — Brand / Color / Type 
2. System Design Decisions — How you chose the model, how you split the workload 
3. Log Design — Ability to answer questions from logs (~1 min per question) 
4. FPS (frames per second throughput) 
5. Presentation



Let's plan the architecture. Active query may be needed for details

This is my rough sketch
The problem: Multi-scale vehicle detection, Multi-camera edge video analytics 
Object detection & tracking → feature extraction (metadata)
With: Edge computing, Computer vision

1. Continuous cheap processing (rule-based color classification, simple model etc.) 
2. Selective expensive processing (Detection, license plate, anomaly detection etc.) 
3. Lightweight output (metadata) and RTSP transmission (for video)

Hardware: Jetson Nano x 2 (May need workload Splitting)
Library: JetPack, CUDA, cuDNN, TensorRT, OpenCV, VPI, DeepStream support on JetPack 4.6.x

Input: Streaming input from 10 cameras 
Output: Metadata 

Constraints: 
1. SS6 Notebook (server) can’t have raw data. However, log is allowed
2. The problem has no training data or annotated data. Pretrained model or public data is needed
3. Could be post-processed on computer
4. Everything is done offline, on 2 Jetson Nano

Techniques 
1. temporal frame differencing → threshold-based model activation  
2. Frame decimation → Run detector sparsely: 1–5 FPS detection per camera
3. Color calibration → Automatic color correction → color distribution match
4. Background subtraction 
Could be useful: Rule-based color detection, edge detection

> YOLO and data augmentation 
tuning confidence threshold of YOLO
> 

Model
- YOLO-Based detection: YOLOv7, YOLO-LIO, OpenDataCam → detection and classification
- DeepSORT → track and identify vehicles. 
- Image processing techniques 

Conditions 
- camera position → camera-angle invariance & background invariance
- lighting → Illumination invariance
- vehicle size  → varying (car approaching near-camera area)
- speed, and traffic flow
- 2 hours. no night & no rain  
- 10 cameras with different positions

Data transmission
Video encoding (compression)      → efficient storage and transmission 
Video decoding (decompression) → AI/CV processing / HiTL

Target
Color → plausibly start rule-based → Automatic color 
Type → detection and classification
Brand → fine-grained recognition

Environment 
- varying camera positions
- luminance invariance 

Dependency challenges 
- Environment setup 
- Pytorch → ONNX 

Optical flow → Dense Inverse Search if too slow 
- Color constancy 
- Light constancy 

Tips
- Need ID assignment for tracking & centroid 
- virtual line → vehicle count 
- Optical flow → Dense Inverse Search if too slow