# 1. KÜTÜPHANELERİ ZORLA KUR VE KONTROL ET
import os
import sys

print("🔧 Kütüphaneler yapılandırılıyor (datasets v2.16.0)...")
# Çakışmaları önlemek için önce kaldırıp sonra kuruyoruz
!pip uninstall -y datasets -q
!pip install -q datasets==2.16.0 func_timeout transformers accelerate fsspec==2023.10.0

# 2. VERSİYON KONTROLÜ (Hata varsa durduracağız)
import datasets
print(f"🧐 Yüklü datasets versiyonu: {datasets.__version__}")

if datasets.__version__.startswith("3."):
    print("❌ HATA: Colab hala eski sürümü görüyor. Lütfen yukarıdan 'Runtime > Restart Session' yapıp tekrar deneyin.")
    sys.exit(1)

print("✅ Versiyon doğru. Test başlıyor...")

# 3. BASE MODEL TEST KODU (CPU MODU - TAM 41 SORU)
import torch
import json
import io
from tqdm import tqdm
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from func_timeout import func_timeout, FunctionTimedOut

# --- AYARLAR ---
MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
OUTPUT_FILE = "results/livecodebench/base_model_summary.json"
os.makedirs("results/livecodebench", exist_ok=True)

# --- MODEL YÜKLEME ---
print(f"⬇️ Model İndiriliyor: {MODEL_ID}")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    # CPU için float32 ve device_map="cpu" kullanıyoruz
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float32, 
        device_map="cpu"
    )
except Exception as e:
    print(f"❌ Model yükleme hatası: {e}")
    sys.exit(1)

# --- DATASET ---
print("📚 Dataset Yükleniyor (AtCoder - Easy - Geniş Filtre)...")
# Bu kısım artık hata vermeyecek çünkü datasets 2.16.0 yükledik
ds = load_dataset("livecodebench/code_generation_lite", split="test", trust_remote_code=True)

# --- FILTER & TRIM (TAM 41 SORU İÇİN) ---
def filter_problems(example):
    if example['platform'] != 'atcoder': return False
    if example['difficulty'] != 'easy': return False
    date = example['contest_date']
    # Geniş aralık
    if "2024-08-01" <= date <= "2025-03-01": 
        return True
    return False

filtered_ds = ds.filter(filter_problems)

TARGET_COUNT = 41
current_count = len(filtered_ds)

if current_count > TARGET_COUNT:
    print(f"⚠️ {current_count} soru bulundu. Son {TARGET_COUNT} tanesi alınıyor...")
    filtered_ds = filtered_ds.select(range(current_count - TARGET_COUNT, current_count))

print(f"🎯 Hedeflenen Soru Sayısı: {len(filtered_ds)}")

# --- TEST FONKSİYONLARI ---
class Capturing(list):
    def __enter__(self):
        self._stdout = sys.stdout
        sys.stdout = self._stringio = io.StringIO()
        return self
    def __exit__(self, *args):
        self.extend(self._stringio.getvalue().splitlines())
        del self._stringio
        sys.stdout = self._stdout

def execute_code_safe(code, input_str):
    input_lines = input_str.strip().split('\n')
    input_iterator = iter(input_lines)
    def mock_input():
        try: return next(input_iterator)
        except StopIteration: return ""
    
    with Capturing() as output_capture:
        exec(code, {'input': mock_input, 'print': print}, {})
    return "\n".join(output_capture).strip()

def run_test_case(code, input_str):
    try:
        return func_timeout(3, execute_code_safe, args=(code, input_str))
    except FunctionTimedOut:
        return "TIMEOUT_ERROR"
    except Exception as e:
        return f"ERROR: {e}"

# --- BENCHMARK DÖNGÜSÜ ---
passed_count = 0
print("\n🚀 Benchmark Başlıyor (CPU Modu)...")

for example in tqdm(filtered_ds):
    prompt_content = example['question_content']
    
    messages = [
        {"role": "system", "content": "You are an expert Python programmer. Please read the problem carefully before writing any Python code. Write ONLY the executable code in a markdown block."},
        {"role": "user", "content": prompt_content}
    ]
    
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )
        
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(inputs.input_ids, generated_ids)
    ]
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    code = response
    if "```python" in code:
        code = code.split("```python")[1].split("```")[0]
    elif "```" in code:
        code = code.split("```")[1].split("```")[0]
    
    is_passed = False
    try:
        if example['public_test_cases']:
            test_case = json.loads(example['public_test_cases'])[0]
            inp = test_case['input']
            exp = test_case['output']
            res = run_test_case(code, inp)
            if res != "TIMEOUT_ERROR" and res.strip() == exp.strip():
                is_passed = True
    except:
        pass
        
    if is_passed:
        passed_count += 1

# --- SONUÇLARI KAYDET ---
pass_rate = (passed_count / len(filtered_ds)) * 100 if len(filtered_ds) > 0 else 0

print(f"\n🏆 BASE MODEL SONUÇLARI (41 SORU):")
print(f"Çözülen: {passed_count}")
print(f"Pass@1: %{pass_rate:.2f}")

summary_data = {
    "base_model": {
        "pass@1": pass_rate / 100,
        "solved": passed_count,
        "total": len(filtered_ds)
    }
}

with open(OUTPUT_FILE, 'w') as f:
    json.dump(summary_data, f, indent=4)

print(f"✅ Sonuçlar kaydedildi: {OUTPUT_FILE}")