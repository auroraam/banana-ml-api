import pandas as pd
import colorsys
import os
from fastapi import FastAPI
from pydantic import BaseModel
from catboost import CatBoostClassifier

# --- 1. Definisi Input (Validasi Otomatis) ---
# Ini memberitahu FastAPI data JSON seperti apa yang kita harapkan
class RGBInput(BaseModel):
    r: float
    g: float
    b: float

# --- 2. Logika Feature Engineering (Copy-paste dari skrip-mu) ---
EPS = 1e-6
feature_cols = [
  'r', 'g', 'b', 'brightness', 'r_chroma', 'g_chroma', 'b_chroma',
  'rg_ratio', 'gb_ratio', 'br_ratio',
  'hue', 'saturation', 'value'
]

def add_features(d):
    d = d.copy()
    for c in ['r','g','b']:
        d[c] = d[c].astype(float)
        
    s = d[['r','g','b']].sum(axis=1) + EPS
    d['brightness'] = s / 3.0
    d['r_chroma'] = d['r'] / s
    d['g_chroma'] = d['g'] / s
    d['b_chroma'] = d['b'] / s
    d['rg_ratio'] = d['r'] / (d['g'] + EPS)
    d['gb_ratio'] = d['g'] / (d['b'] + EPS)
    d['br_ratio'] = d['b'] / (d['r'] + EPS)
    
    hsv_list = d[['r','g','b']].apply(
        lambda row: colorsys.rgb_to_hsv(row['r']/255, row['g']/255, row['b']/255), axis=1
    )
    d['hue'] = [h for h,s,v in hsv_list]
    d['saturation'] = [s for h,s,v in hsv_list]
    d['value'] = [v for h,s,v in hsv_list]
    return d

# --- 3. Inisialisasi Aplikasi dan Model ---
# Ini hanya akan berjalan SATU KALI saat server startup
app = FastAPI()
model = CatBoostClassifier()
model.load_model("catboost_banana_model.cbm")
print("Model CatBoost berhasil dimuat.")


# --- 4. Definisikan Endpoint API ---
@app.get("/")
def read_root():
    return {"status": "Banana ML API is running!"}

@app.post("/predict")
async def predict_ripeness(input_data: RGBInput):
    # 1. Ubah input JSON (Pydantic) menjadi DataFrame
    #    (model.predict() butuh DataFrame, bukan cuma list)
    temp_df = pd.DataFrame([{
        'r': input_data.r, 
        'g': input_data.g, 
        'b': input_data.b
    }])
    
    # 2. Jalankan feature engineering
    features_df = add_features(temp_df)
    
    # 3. Pastikan urutan kolom benar
    x_input = features_df[feature_cols]
    
    # 4. Lakukan prediksi
    try:
        pred_raw = model.predict(x_input)
        prediction = pred_raw[0][0] # Ambil hasil (cth: 'mentah')
        
        # 5. Kembalikan sebagai JSON
        return {
            "input": input_data,
            "prediction": prediction
        }
    except Exception as e:
        return {"error": str(e)}