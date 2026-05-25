from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from crello_layout_templates import (extract_sequence_example, crello_to_objects)
# from layout_analyzer import (extract_feature, extract_layout_features)
from layout_analyzer_v2 import (extract_feature, extract_layout_features)
import tensorflow as tf
import os
import joblib
import numpy as np
import requests
import json

app = FastAPI()

# Allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------
# Dataset
# ---------------------------
path = "../datasets/canvas-vae_crello-dataset-v2/"
## use all (train + val + test) to get template
all_files = tf.io.gfile.glob(path + "*.tfrecord")

TEMPLATE_CACHE = {}

def load_templates():
    global TEMPLATE_CACHE
    TEMPLATE_CACHE = {}
    print("Loading Crello templates...")

    dataset = tf.data.TFRecordDataset(all_files)
    count = 0

    for raw in dataset:
        example = extract_sequence_example(raw.numpy())
        fmt = example["format"].decode()

        if fmt not in TEMPLATE_CACHE:
            TEMPLATE_CACHE[fmt] = []

        # keep max 20 per format
        if len(TEMPLATE_CACHE[fmt]) < 50:
            TEMPLATE_CACHE[fmt].append({
                "id": example["id"].decode(),
                "format": fmt,
                "category": example["category"].decode(),
                "group": example["group"].decode(),
                "canvas_width": int(example["canvas_width"]),
                "canvas_height": int(example["canvas_height"]),
                "objects": crello_to_objects(example)["objects"]
            })
            count += 1
    
    print(f"Loaded {count} templates")
    print("Formats found:", list(TEMPLATE_CACHE.keys())[:10])


@app.on_event("startup")
def startup_event():
    try:
        load_templates()
    except Exception as e:
        print("Startup failed:", str(e))


@app.get("/templates")
def get_templates(format: str = "Poster"):
    templates = TEMPLATE_CACHE.get(format, [])

    return templates[:50]

@app.get("/formats")
def get_formats():
    return list(TEMPLATE_CACHE.keys())

# ---------------------------
# MODEL
# ---------------------------
model = joblib.load("layout_quality_model_xgb_tuned.pkl") 
# model = joblib.load("layout_quality_model_rfc.pkl") 
feature_names = joblib.load("feature_names_v2.pkl") 

# LM Studio API call 
LM_STUDIO_URL = "http://127.0.0.1:1234/v1/chat/completions"

def get_layout_feedback(features):
    feature_text = "\n".join(
        [f"{k}: {round(float(v), 4)}" for k, v in features.items()]
    )

    prompt = f"""Analyze this layout using the metrics below.

Metrics:
{feature_text}

Return ONLY valid JSON with NO markdown, NO extra text.

{{
  "interpretation": "1-2 sentences summarizing the layout quality",
  "strengths": ["strength1", "strength2"],
  "problems": ["problem1", "problem2"],
  "suggestions": ["suggestion1", "suggestion2"],
  "assessment": {{
    "rating": "Excellent/Good/Fair/Poor",
    "explanation": "brief explanation"
  }}
}}"""

    try:
        response = requests.post(
            LM_STUDIO_URL,
            json={
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a UI/UX design critic. Return ONLY valid JSON. No markdown. No extra text."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.2,
                "max_tokens": 500  # Increased from 250
            },
            timeout=30
        )

        result = response.json()
        
        print("\n=== LM STUDIO RAW RESPONSE ===")
        print(json.dumps(result, indent=2))

        # Get the message
        msg = result["choices"][0]["message"]
        
        # Try content first, then reasoning_content
        content = msg.get("content", "").strip()
        if not content:
            content = msg.get("reasoning_content", "").strip()
        
        # Clean up the content - remove any "Here's a thinking process" text
        if "Here's a thinking process" in content:
            # Find where the JSON starts
            json_start = content.find('{')
            if json_start != -1:
                content = content[json_start:]
        
        print(f"\n=== CLEANED CONTENT ===")
        print(content[:500])  # Print first 500 chars
        
        # Try to parse JSON
        try:
            # Find JSON object in the content
            json_start = content.find('{')
            json_end = content.rfind('}') + 1
            if json_start != -1 and json_end > json_start:
                json_str = content[json_start:json_end]
                feedback = json.loads(json_str)
            else:
                raise ValueError("No JSON found")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"JSON parse error: {e}")
            # Fallback: return structured response from parsed metrics
            feedback = {
                "interpretation": f"Layout has {features['num_elements']} elements with {features['overlap_ratio']*100:.0f}% overlap and {features['balance_score']*100:.0f}% balance score.",
                "strengths": ["Good alignment" if features['alignment_score'] > 0.8 else ""],
                "problems": ["High overlap" if features['overlap_ratio'] > 0.3 else "", "Poor balance" if features['balance_score'] < 0.4 else ""],
                "suggestions": ["Reduce overlapping elements" if features['overlap_ratio'] > 0.3 else "", "Improve balance" if features['balance_score'] < 0.4 else ""],
                "assessment": {
                    "rating": "Good" if features['balance_score'] > 0.6 and features['overlap_ratio'] < 0.2 else "Poor",
                    "explanation": "Based on quantitative metrics"
                }
            }
        
        return feedback

    except Exception as e:
        print("LM Studio error:", e)
        return {
            "interpretation": "AI analysis temporarily unavailable.",
            "strengths": [],
            "problems": [],
            "suggestions": [],
            "assessment": {
                "rating": "Unknown",
                "explanation": "AI analysis failed. Using rule-based assessment."
            }
        }

@app.post("/analyze_v2")
def analyze_layout(data: dict):
    # Get raw data from frontend
    layout = data.get("content", {})
    canvas_width = max(data.get("canvas_width", 900), 1)  # Prevent division by zero
    canvas_height = max(data.get("canvas_height", 900), 1)
    
    print(f"Normalizing {len(layout.get('objects', []))} objects from {canvas_width}x{canvas_height}")
    
    # Use min dimension for font scaling (better for typography)
    min_canvas_dim = min(canvas_width, canvas_height)
    
    normalized_layout = {
        "canvas_width": canvas_width,
        "canvas_height": canvas_height,
        "objects": []
    }
    
    for obj in layout.get("objects", []):
        normalized_obj = {}
        
        # Copy non-spatial properties
        for key in ['type', 'fill', 'opacity', 'text', 'font', 'textAlign']:
            if key in obj:
                normalized_obj[key] = obj[key]
        
        # CRITICAL FIX: Apply scaleX/scaleY to width/height
        actual_width = obj.get('width', 0) * obj.get('scaleX', 1)
        actual_height = obj.get('height', 0) * obj.get('scaleY', 1)
        
        # Normalize spatial properties with scale applied
        normalized_obj['left'] = obj.get('left', 0) / canvas_width
        normalized_obj['top'] = obj.get('top', 0) / canvas_height
        normalized_obj['width'] = actual_width / canvas_width
        normalized_obj['height'] = actual_height / canvas_height
        
        # Store original scale values (though they're now applied)
        normalized_obj['scaleX'] = 1  # Reset to 1 since applied
        normalized_obj['scaleY'] = 1  # Reset to 1 since applied
        normalized_obj['angle'] = obj.get('angle', 0)
        normalized_obj['opacity'] = obj.get('opacity', 1)
        
        # Handle text properties with improved font scaling
        if 'text' in obj:
            normalized_obj['text'] = obj['text']
        if 'fontSize' in obj:
            # Use min dimension for better typography scaling
            normalized_obj['fontSize'] = obj['fontSize'] / min_canvas_dim
        if 'fontFamily' in obj:
            normalized_obj['font'] = obj['fontFamily']
        if 'textAlign' in obj:
            normalized_obj['textAlign'] = obj['textAlign']
        
        # OPTIONAL: Precompute bbox for efficiency
        x1 = normalized_obj['left']
        y1 = normalized_obj['top']
        x2 = x1 + normalized_obj['width']
        y2 = y1 + normalized_obj['height']
        normalized_obj['bbox'] = (x1, y1, x2, y2)
        
        normalized_layout['objects'].append(normalized_obj)


    print("\n=== DEBUG NORMALIZED OBJECT SAMPLE ===")
    if normalized_layout['objects']:
        sample = normalized_layout['objects'][0]
        print(f"Sample obj: left={sample.get('left')}, top={sample.get('top')}, width={sample.get('width')}, height={sample.get('height')}")
    print(f"Total objects: {len(normalized_layout['objects'])}")
    
    # Extract features (expects normalized 0-1 coordinates)
    features = extract_layout_features(normalized_layout)

    # After feature extraction
    print("\n=== FEATURES ===")
    for k, v in features.items():
        print(f"{k}: {v}")

    # Before prediction
    print(f"\nFeature vector (order): {[features[name] for name in feature_names]}")
    
    if features is None:
        return {
            "score": 0,
            "prediction": "Poor",
            "confidence": 0,
            "issues": ["No objects found"]
        }
    
    # Use consistent feature order
    X = np.array([[features[name] for name in feature_names]])
    
    prediction = model.predict(X)[0]
    probability = model.predict_proba(X)[0][1]
    score = round(probability * 100)

    print(f"Probabilities: bad={model.predict_proba(X)[0][0]:.4f}, good={model.predict_proba(X)[0][1]:.4f}")
    
    
    # Improved issues with percentile-based thresholds (adjust based on data)
    issues = []
    if features["overlap_ratio"] > 0.2:
        issues.append("Too many overlapping elements")
    if features["balance_score"] < 0.4:
        issues.append("Layout feels visually unbalanced")
    if features["alignment_score"] < 0.7:  # Adjusted from 0.8 to be less aggressive
        issues.append("Objects may be poorly aligned")
    if features["element_density"] > 3.0:
        issues.append("Layout feels too crowded")
    if features["spacing_variance"] > 0.05:
        issues.append("Spacing is inconsistent")

    ai_feedback = get_layout_feedback(features)

    print(ai_feedback)

    # Convert ML features into UI-friendly metrics
    metrics = {
        "coverage_ratio": float(
            max(0, min(features.get("coverage_ratio", 0), 1))
        ),
    
        "alignment_score": float(
            max(0, min(features.get("alignment_score", 0), 1))
        ),
    
        # spacing variance -> consistency
        # lower variance = better consistency
        "spacing_consistency": float(
            max(
                0,
                min(
                    1 - (features.get("spacing_variance", 0) * 10),
                    1,
                ),
            )
        ),
    
        # overlap is bad when high
        "overlap_ratio": float(
            max(0, min(features.get("overlap_ratio", 0), 1))
        ),
    
        # density normalization
        # your density can exceed 1 so compress it
        "content_density": float(
            max(
                0,
                min(features.get("element_density", 0) / 5, 1),
            )
        ),
    
        "balance_score": float(
            max(0, min(features.get("balance_score", 0), 1))
        ),
    }
    
    print("\n=== UI METRICS ===")
    for k, v in metrics.items():
        print(f"{k}: {v:.2f}")
    
    return {
        "score": score,
        "prediction": "Good" if prediction == 1 else "Poor",
        "confidence": float(probability),
        "issues": issues,
        "features": features,
        "metrics": metrics,
        "feedback": ai_feedback
    }
