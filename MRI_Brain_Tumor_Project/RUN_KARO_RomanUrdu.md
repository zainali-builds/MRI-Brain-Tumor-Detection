# MRI Project — Chalane ka asaan tareeqa (Roman Urdu)

Ye project **ready-to-use** hai, model pehle se trained hai.
Sirf **Python 3.12** chahiye (3.15 par TensorFlow nahi chalta).

## Tareeqa 1 — Sab se asaan (double-click)

1. Zip ko **naye folder** mein extract karo, maslan `D:\MRI_Brain_Tumor_Project`
2. **`run_windows.bat`** par double-click karo.
3. Pehli dafa libraries install hongi (internet chahiye, kuch minutes lagenge).
   Agar Python 3.12 na ho to window khud bata degi ke kya install karna hai.
4. Browser mein app khul jayegi (http://localhost:8501).
5. Sample image par click karo ya apni MRI upload karo → **Analyze MRI** dabao.
   Result ayega: **Tumor / No Tumor** + confidence + tumor type + Grad-CAM heatmap.
6. Band karne ke liye black window band kar do.

## Tareeqa 2 — VS Code mein

1. VS Code kholo → **File → Open Folder** → `MRI_Brain_Tumor_Project` folder select karo.
2. **Terminal → New Terminal** kholo.
3. Ye commands aik aik karke chalao (exact yahi likhna hai):
   ```
   py -3.12 -m venv .venv
   .venv\Scripts\python.exe -m pip install -r requirements.txt
   .venv\Scripts\python.exe -m streamlit run app.py
   ```
4. Interpreter select karna ho to **Ctrl+Shift+P** → `Python: Select Interpreter`
   → `.venv\Scripts\python.exe` wala choose karo.
5. Aik image test karne ke liye:
   ```
   .venv\Scripts\python.exe predict.py samples\sample_glioma.jpg
   ```
6. Tests chalane ke liye:
   ```
   .venv\Scripts\python.exe -m unittest discover -s tests -v
   ```

## Zaroori baatein

- Ye sirf **university / educational prototype** hai, asal medical diagnosis
  ke liye **nahi** hai.
- Dataset wali baat samajhne ke liye `docs\DATASET_NOTE.md` zaroor parho —
  jo notebook mili thi wo dataset nahi hai aur us mein trained model bhi nahi.
- Dobara train karna ho to dataset `data\raw\` mein rakho (tareeqa
  `data\README.md` mein hai), phir `train.py` chalao.
- Result ki asal report `reports\evaluation_report.md` mein hai:
  Tumor/No Tumor accuracy **98.96%** (1,056 test images par).
