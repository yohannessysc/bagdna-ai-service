# BagDNA AI Service

Python FastAPI microservice for bag fingerprinting and verification.

## Features

- Bag fingerprint extraction from images (color, texture, shape)
- Fingerprint comparison and matching
- Confidence scoring
- Batch verification
- OpenCV + PyTorch for image processing

## Tech Stack

- FastAPI
- OpenCV (cv2)
- PyTorch
- NumPy / SciPy / scikit-learn
- Pydantic

## Getting Started

### Prerequisites

- Python 3.10+
- pip or conda

### Installation

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Environment Setup

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

### Run Service

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Service runs at `http://localhost:8000`

Swagger UI: `http://localhost:8000/docs`

## API Endpoints

### Health

- `GET /health` - Health check

### Fingerprinting

- `POST /fingerprint` - Extract fingerprint from image
- `POST /verify` - Verify if two fingerprints match
- `POST /batch-verify` - Batch verification
- `GET /models` - List available models

### Request Examples

**Extract fingerprint:**

```bash
curl -X POST "http://localhost:8000/fingerprint" \
  -H "Content-Type: application/json" \
  -d '{"image_url": "path/to/image.jpg"}'
```

**Verify bags:**

```bash
curl -X POST "http://localhost:8000/verify" \
  -H "Content-Type: application/json" \
  -d '{
    "original_fingerprint": "fp1",
    "current_fingerprint": "fp2"
  }'
```

## Project Structure

```
bagdna-ai-service/
├── app/
│   ├── main.py              # FastAPI app
│   └── config.py            # Configuration
├── models/
│   └── fingerprint.py       # Fingerprinting logic
├── utils/
│   └── image_processing.py  # Image utilities
├── requirements.txt
└── README.md
```

## Development Notes

### Feature Extraction

The fingerprinting module extracts:

- Color histograms (RGB, LAB)
- Texture features (edges, gradients)
- Shape descriptors (keypoints, contours)
- Dominant colors (k-means)

### Matching Algorithm

Uses cosine similarity on combined feature vectors to determine if two bags are the same.

### MVP Status

Current implementation:

- ✅ FastAPI structure
- ✅ Basic fingerprint endpoints
- 🔄 OpenCV feature extraction (ready to implement)
- 🔄 PyTorch model loading (future)
- 🔄 Advanced matching algorithms (future)

## Testing

```bash
# Run with test data
python -m pytest
```

## Integration with Backend

The AI Service is called by the backend API:

```
Backend (C# .NET)
    ↓
FastAPI AI Service
    ↓
Image Analysis + Comparison
```

## Contributing

1. Create feature branch
2. Add tests
3. Commit and push
4. Create PR

## License

Proprietary - BagDNA
