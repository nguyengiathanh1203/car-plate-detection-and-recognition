# Architecture Diagram

The application serves a browser-based interface and REST API from one FastAPI process. Image and video jobs run sequentially through a shared inference pipeline and write temporary results to local storage.

## Application Architecture

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart TD
    subgraph Client["Client Layer"]
        Browser["Web Browser"]
    end
    subgraph Access["Public Access"]
        Tunnel["Cloudflare Tunnel"]
    end
    subgraph App["Application Layer - FastAPI"]
        Frontend["HTML CSS JavaScript"]
        API["REST API"]
        Store["In-memory Job Store"]
        Worker["Single Worker Queue"]
    end
    subgraph Inference["Inference Pipeline"]
        Plate["YOLO Plate Detector"]
        Enhance["Crop and Enhance"]
        Characters["YOLO Character Detector"]
        Classifier["ResNet50 Feature Extractor"]
        SVM["Linear SVM Classifier"]
        Assembly["Sort and Assemble"]
    end
    subgraph LocalFiles["Local Files"]
        Weights[("Model Weights")]
        Runtime[("Temporary Inputs and Results")]
    end

    Browser -->|"HTTPS requests"| Tunnel
    Tunnel -->|"Forward to local server"| API
    API -->|"Serve interface"| Frontend
    Frontend -->|"Upload and poll jobs"| API
    API -->|"Create and read jobs"| Store
    Store -->|"Submit work"| Worker
    Worker -->|"Run inference"| Plate
    Plate -->|"Plate crops"| Enhance
    Enhance -->|"Enhanced crops"| Characters
    Characters -->|"Character crops"| Classifier
    Classifier -->|"256 feature values"| SVM
    SVM -->|"Character labels"| Assembly
    Weights -.->|"Load at startup"| Plate
    Weights -.->|"Load at startup"| Characters
    Weights -.->|"Load at startup"| Classifier
    Weights -.->|"Load at startup"| SVM
    Worker -->|"Write source and result media"| Runtime
    Worker -->|"Update status and result"| Store
    Store -->|"Return job status"| API
    API -->|"Serve result media"| Browser
```

### Technology Stack Summary

| Layer | Technology | Version | Purpose |
| --- | --- | --- | --- |
| User interface | HTML, CSS, JavaScript | Browser-native | File selection, progress, result display, and export |
| Web/API | FastAPI, Uvicorn | See `backend/requirements.txt` | Serve the interface and asynchronous job endpoints |
| Detection | Ultralytics YOLO, PyTorch | See `backend/requirements.txt` | Detect plate and character regions |
| Image processing | OpenCV, Pillow, NumPy | See `backend/requirements.txt` | Decode, crop, enhance, and render images |
| Character classification | ResNet50, Linear SVM | ResNet metadata in `backend/model_config.json` | Extract character features and classify labels |
| Video output | imageio-ffmpeg | See `backend/requirements.txt` | Encode annotated MP4 results |

### Data Storage & External Services

The application has no database, cache, or message broker. Job state is held in the FastAPI process memory; uploads and generated media are stored temporarily under `.runtime`. Model weights are read from local files under `backend/models`. In the documented VPS deployment, Cloudflare Tunnel forwards public web traffic to the local FastAPI listener. The tunnel is an access path, not an application data store.

### Key Architectural Decisions

- The frontend and REST API are served by the same FastAPI application, so the browser uses same-origin requests.
- Jobs are processed by a single worker to match the in-memory job store and avoid loading duplicate model instances.
- Uploaded data and results are temporary local artifacts; job status is not restored after a server restart.
- The current classifier implementation also expects `backend/weights/linear_svm.joblib`; this artifact is not present in the workspace and must be supplied before end-to-end inference can be considered verified.

## Component Relationships

<!-- mermaid-checked: no \n, no em-dash/en-dash, no {} in labels, subgraphs are id["label"], arrows are -->|"label"|, all subgraphs closed by end, ids unique -->
```mermaid
flowchart LR
    subgraph cPresentation["Presentation"]
        cBrowser["Browser"]
        cFrontend["HTML CSS JavaScript"]
    end
    subgraph cOrchestration["API and Orchestration"]
        cAPI["FastAPI Routes"]
        cJobs["Job Store"]
        cExecutor["Thread Pool Worker"]
    end
    subgraph cInference["Inference Components"]
        cEngine["Recognition Engine"]
        cPrep["Image Preprocessing"]
        cPlate["Plate Detector"]
        cChar["Character Detector"]
        cClassifier["ResNet and SVM"]
        cAssembly["Plate Assembly"]
        cPrediction["Prediction Log Builder"]
    end
    subgraph cInfrastructure["Local Infrastructure"]
        cConfig["Runtime Configuration"]
        cWeights["Model Weight Files"]
        cRuntime["Temporary Runtime Files"]
    end

    cBrowser -->|"Use application"| cFrontend
    cFrontend -->|"Upload poll and cancel"| cAPI
    cAPI -->|"Create and inspect"| cJobs
    cJobs -->|"Submit job"| cExecutor
    cExecutor -->|"Invoke"| cEngine
    cEngine -->|"Decode crop and enhance"| cPrep
    cPrep -->|"Plate image"| cPlate
    cPlate -->|"Plate region"| cChar
    cChar -->|"Character crops"| cClassifier
    cClassifier -->|"Labels and scores"| cAssembly
    cAssembly -->|"Structured result"| cEngine
    cEngine -->|"Completed result"| cPrediction
    cPrediction -->|"Write JSON log"| cRuntime
    cEngine -->|"Write media files"| cRuntime
    cWeights -.->|"Load weights"| cEngine
    cConfig -.->|"Limits and thresholds"| cAPI
    cConfig -.->|"Device and thresholds"| cEngine
    cJobs -->|"Status and result"| cAPI
    cAPI -->|"JSON and media URLs"| cFrontend
```

### Component Inventory

| Component | Layer | Type | Responsibility |
| --- | --- | --- | --- |
| HTML CSS JavaScript | Presentation | Static web client | Select files, submit jobs, poll progress, render and export results |
| FastAPI Routes | API and Orchestration | HTTP API | Validate uploads, create jobs, report status, and serve output files |
| Job Store | API and Orchestration | In-memory state | Track job status, results, errors, and cancellation events |
| Thread Pool Worker | API and Orchestration | Sequential executor | Run recognition jobs one at a time |
| Recognition Engine | Inference Components | Pipeline coordinator | Load models and coordinate image/video inference |
| Image Preprocessing | Inference Components | Image utility | Decode, resize, crop, enhance, and annotate media |
| Plate Detector | Inference Components | YOLO model | Locate plate regions |
| Character Detector | Inference Components | YOLO model | Locate character regions within each plate |
| ResNet and SVM | Inference Components | Feature extractor and classifier | Generate character features and predict character labels |
| Plate Assembly | Inference Components | Result processor | Sort characters and group repeated video detections |
| Prediction Log Builder | Inference Components | Result serializer | Build structured prediction metadata and timing |
| Runtime Configuration | Local Infrastructure | Settings module | Supply model paths, device, and processing limits |
| Model Weight Files | Local Infrastructure | Local artifacts | Provide detector and classifier parameters |
| Temporary Runtime Files | Local Infrastructure | Local file storage | Hold input, result media, and prediction JSON until cleanup |
