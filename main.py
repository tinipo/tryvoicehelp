import sys
import os
import queue
import json
import threading
import time
import zipfile
import urllib.request
import shutil
import psutil
import sounddevice as sd
from vosk import Model, KaldiRecognizer

SAMPLE_RATE = 16000
BLOCK_SIZE = 8000

MODEL_REGISTRY = {
    "model": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-ru-0.42.zip",
        "zip": "vosk-model-ru-0.42.zip",
        "extracted": "vosk-model-ru-0.42",
    },
    "model_small": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip",
        "zip": "vosk-model-small-ru-0.22.zip",
        "extracted": "vosk-model-small-ru-0.22",
    },
    "model_en": {
        "url": "https://alphacephei.com/vosk/models/vosk-model-small-en-us-0.15.zip",
        "zip": "vosk-model-small-en-us-0.15.zip",
        "extracted": "vosk-model-small-en-us-0.15",
    },
}

RU_MODELS = {
    "0": ("model", "RU полная (vosk-model-ru-0.42, ~1.8 ГБ)"),
    "1": ("model_small", "RU лёгкая (vosk-model-small-ru-0.22, ~45 МБ)"),
}
EN_MODEL_DIR = "model_en"

audio_queue: queue.Queue[bytes] = queue.Queue()
stop_event = threading.Event()


def download_and_extract(target_dir):
    info = MODEL_REGISTRY.get(target_dir)
    if not info:
        print(f"Нет данных для загрузки '{target_dir}'.")
        return False

    url = info["url"]
    zip_name = info["zip"]
    extracted_name = info["extracted"]

    print(f"\n  Скачиваю {url}")

    try:
        def _progress(block_num, block_size, total_size):
            downloaded = block_num * block_size
            if total_size > 0:
                pct = min(100, downloaded * 100 // total_size)
                mb = downloaded / (1024 * 1024)
                total_mb = total_size / (1024 * 1024)
                sys.stdout.write(f"\r  {mb:.1f} / {total_mb:.1f} МБ ({pct}%)")
                sys.stdout.flush()

        urllib.request.urlretrieve(url, zip_name, reporthook=_progress)
        print("\n  Распаковываю...", flush=True)
    except Exception as e:
        print(f"\n  Ошибка загрузки: {e}")
        return False

    try:
        with zipfile.ZipFile(zip_name, "r") as zf:
            zf.extractall(".")
        if os.path.isdir(extracted_name):
            shutil.move(extracted_name, target_dir)
        print(f"  Готово: {target_dir}/")
        return True
    except Exception as e:
        print(f"\n  Ошибка распаковки: {e}")
        return False
    finally:
        if os.path.exists(zip_name):
            os.remove(zip_name)


def ensure_model(target_dir, label):
    if os.path.isdir(target_dir):
        return True
    print(f"\n  Модель '{label}' не найдена в '{target_dir}/'.")
    ans = input("  Скачать автоматически? (y/n): ").strip().lower()
    if ans not in ("y", "д", "yes", "да", ""):
        return False
    return download_and_extract(target_dir)


def audio_callback(indata, frames, time_info, status):
    if status:
        print(f"[аудио] {status}", file=sys.stderr)
    audio_queue.put(bytes(indata))


def get_folder_size_mb(path):
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total / (1024 * 1024)


def avg_confidence(result):
    words = result.get("result", [])
    if not words:
        return 0.0
    return sum(w.get("conf", 0) for w in words) / len(words)


def resource_monitor(pid):
    proc = psutil.Process(pid)
    while not stop_event.is_set():
        try:
            cpu = proc.cpu_percent(interval=1)
            mem = proc.memory_info()
            ram_mb = mem.rss / (1024 * 1024)
            sys.stderr.write(
                f"\r[ресурсы] CPU: {cpu:5.1f}%  |  RAM: {ram_mb:6.1f} МБ   "
            )
            sys.stderr.flush()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            break
        stop_event.wait(2)
    sys.stderr.write("\r" + " " * 50 + "\r")
    sys.stderr.flush()


def choose_ru_model():
    print("Выберите русскую модель:\n")
    for key, (folder, label) in RU_MODELS.items():
        status = "" if os.path.isdir(folder) else " [не скачана]"
        print(f"  [{key}] {label}{status}")

    print()
    choice = input("Введите 0 или 1: ").strip()

    if choice not in RU_MODELS:
        print("Неверный выбор.")
        sys.exit(1)

    folder, label = RU_MODELS[choice]

    if not ensure_model(folder, label):
        print("Модель недоступна.")
        sys.exit(1)

    return folder, label


def load_model(path, name):
    size_mb = get_folder_size_mb(path)
    print(f"  {name}: {size_mb:.0f} МБ ...", end=" ", flush=True)
    t0 = time.time()
    model = Model(path)
    print(f"OK ({time.time() - t0:.1f} с)")
    return model


def main():
    ru_folder, ru_label = choose_ru_model()

    has_en = os.path.isdir(EN_MODEL_DIR)
    if not has_en:
        print(f"\nАнглийская модель не найдена в '{EN_MODEL_DIR}/'.")
        ans = input("Скачать для авто-определения языка? (y/n): ").strip().lower()
        if ans in ("y", "д", "yes", "да", ""):
            has_en = download_and_extract(EN_MODEL_DIR)
        if not has_en:
            print("Продолжаю без английской модели.\n")

    print("\nЗагружаю модели:")
    ru_model = load_model(ru_folder, f"RU ({ru_label})")
    rec_ru = KaldiRecognizer(ru_model, SAMPLE_RATE)
    rec_ru.SetWords(True)

    rec_en = None
    if has_en:
        en_model = load_model(EN_MODEL_DIR, "EN")
        rec_en = KaldiRecognizer(en_model, SAMPLE_RATE)
        rec_en.SetWords(True)

    ram_after = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    mode = "RU + EN (авто)" if rec_en else "только RU"
    print(f"\nРежим: {mode}  |  RAM: {ram_after:.0f} МБ")
    print("Слушаю микрофон... (Ctrl+C для выхода)\n", flush=True)

    monitor = threading.Thread(
        target=resource_monitor, args=(os.getpid(),), daemon=True
    )
    monitor.start()

    with sd.RawInputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        dtype="int16",
        channels=1,
        callback=audio_callback,
    ):
        while True:
            data = audio_queue.get()

            if rec_en is None:
                if rec_ru.AcceptWaveform(data):
                    result = json.loads(rec_ru.Result())
                    text = result.get("text", "")
                    if text:
                        sys.stdout.write(f"\r{'':80}\r>>> {text}\n")
                        sys.stdout.flush()
                else:
                    partial = json.loads(rec_ru.PartialResult())
                    p = partial.get("partial", "")
                    if p:
                        sys.stdout.write(f"\r    ... {p}{'':40}")
                        sys.stdout.flush()
                continue

            ru_done = rec_ru.AcceptWaveform(data)
            en_done = rec_en.AcceptWaveform(data)

            if ru_done or en_done:
                ru_res = json.loads(rec_ru.Result() if ru_done else rec_ru.FinalResult())
                en_res = json.loads(rec_en.Result() if en_done else rec_en.FinalResult())

                ru_text = ru_res.get("text", "")
                en_text = en_res.get("text", "")
                ru_conf = avg_confidence(ru_res)
                en_conf = avg_confidence(en_res)

                if en_text and en_conf > ru_conf:
                    sys.stdout.write(f"\r{'':80}\r[EN] >>> {en_text}\n")
                elif ru_text:
                    sys.stdout.write(f"\r{'':80}\r[RU] >>> {ru_text}\n")

                sys.stdout.flush()
            else:
                partial = json.loads(rec_ru.PartialResult())
                p = partial.get("partial", "")
                if p:
                    sys.stdout.write(f"\r    ... {p}{'':40}")
                    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        stop_event.set()
        print("\nЗавершено.")
