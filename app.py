import glob
import os
import time
import threading
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import scrolledtext

import numpy as np
import pyaudiowpatch as pyaudio
import speech_recognition as sr
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pynput import keyboard

try:
    from pypdf import PdfReader
    PYPDF_AVAILABLE = True
except ImportError:
    PYPDF_AVAILABLE = False

# ================= KONFIGURASI FINAL =================
MODEL_NAME = "gemini-3.5-flash-lite"
TARGET_SAMPLE_RATE = 16000
MAX_RECORD_SECONDS = 120    # Batas durasi rekam (detik)
CHUNK_SECONDS = 40          # Potong otomatis per 40 detik agar STT Google aman
MAX_OUTPUT_TOKENS = 220     # Batas ketat agar jawaban padat dan muat 1 layar
HISTORY_FILE = "riwayat_qa.txt"
DEFAULT_USE_TXT = True      # True = TXT mulai ON
DEFAULT_USE_PDF = False     # False = PDF mulai OFF (hemat kuota TPM)
# =====================================================

load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")
if not API_KEY:
    raise ValueError("GEMINI_API_KEY belum diisi di file .env!")

client = genai.Client(api_key=API_KEY)


def muat_materi_txt():
    if not os.path.exists("materi.txt"):
        print("[INFO] materi.txt tidak ditemukan.")
        return ""
    try:
        with open("materi.txt", "r", encoding="utf-8", errors="ignore") as f:
            teks = f.read().strip()
        print(f"[INFO] materi.txt dimuat: {len(teks)} karakter")
        return teks
    except Exception as e:
        print(f"[WARN] Gagal membaca materi.txt: {e}")
        return ""


def muat_materi_pdf():
    daftar_pdf = sorted(glob.glob("*.pdf"))
    if not daftar_pdf:
        print("[INFO] Tidak ada file .pdf di folder proyek (mode PDF nonaktif).")
        return "", 0

    if not PYPDF_AVAILABLE:
        print("[WARN] File .pdf ditemukan, tapi pypdf belum terinstal. Jalankan: pip install pypdf")
        return "", 0

    bagian = []
    jumlah_berhasil = 0
    for pdf_path in daftar_pdf:
        try:
            reader = PdfReader(pdf_path)
            halaman_teks = []
            for idx, page in enumerate(reader.pages, start=1):
                isi = (page.extract_text() or "").strip()
                if isi:
                    halaman_teks.append(f"[Hal {idx}]\n{isi}")

            teks_pdf = "\n".join(halaman_teks).strip()
            if teks_pdf:
                bagian.append(f"=== SUMBER PDF: {pdf_path} ===\n{teks_pdf}")
                jumlah_berhasil += 1
                print(f"[INFO] {pdf_path} dimuat: {len(reader.pages)} hal, {len(teks_pdf)} karakter")
            else:
                print(f"[WARN] {pdf_path} kosong/hasil scan gambar, dilewati.")
        except Exception as e:
            print(f"[WARN] Gagal membaca {pdf_path}: {e}")

    gabungan_pdf = "\n\n".join(bagian)
    if len(gabungan_pdf) > 40000:
        print(f"[WARN] Teks PDF cukup panjang ({len(gabungan_pdf)} kar) — pantau limit TPM jika bertanya beruntun.")
    return gabungan_pdf, jumlah_berhasil


MATERI_TXT = muat_materi_txt()
MATERI_PDF, JUMLAH_PDF = muat_materi_pdf()


def buat_system_prompt(pakai_txt, pakai_pdf):
    use_txt = pakai_txt and bool(MATERI_TXT)
    use_pdf = pakai_pdf and bool(MATERI_PDF)

    bagian = []
    if use_txt:
        bagian.append(f"=== SUMBER UTAMA (materi.txt) ===\n{MATERI_TXT}")
    if use_pdf:
        bagian.append(MATERI_PDF)

    if use_txt and use_pdf:
        mode = "TXT+PDF"
        konteks = "\n\n".join(bagian)
    elif use_txt:
        mode = "TXT"
        konteks = "\n\n".join(bagian)
    elif use_pdf:
        mode = "PDF"
        konteks = "\n\n".join(bagian)
    else:
        mode = "UMUM"
        konteks = "Tidak ada acuan materi yang diaktifkan. Jawab berdasarkan pengetahuan umum akademik."

    prompt = f"""
Kamu adalah asisten Q&A sidang/presentasi mahasiswa secara real-time.
Berikan jawaban yang siap langsung diucapkan mahasiswa kepada dosen penguji berdasarkan acuan materi di bawah ini.

ACUAN MATERI PRESENTASI:
{konteks}

ATURAN KETAT JAWABAN:
- WAJIB teks biasa (plain text). DILARANG KERAS memakai simbol Markdown (*, **, #, _, `).
- Gunakan bahasa lisan mahasiswa yang profesional, sopan, tegas, dan akademik—enak langsung dibaca dan diucapkan (misalnya mulai singkat dengan "Baik Pak/Bu," lalu langsung ke intinya).
- WAJIB RINGKAS dan TIDAK BERTELE-TELE: total jawaban maksimal 60 sampai 85 kata saja agar muat dalam 1 layar.
- Langsung pecah ke 2 sampai 3 poin bernomor (1., 2., 3.), maksimal 1 kalimat padat per poin. Jangan beri paragraf pengantar panjang atau kalimat penutup basa-basi.
- Tidak perlu memanjangkan singkatan yang sudah umum (cukup tulis KLHK, BNPB, BMKG, OOP, dsb.) dan jangan mendefinisikan istilah dasar yang tidak ditanyakan.
- Prioritaskan data, metode, dan angka dari acuan materi. Jika TXT dan PDF sama-sama aktif dan berbeda, utamakan materi.txt.
- JIKA pertanyaan tidak ada di acuan materi (atau mode UMUM aktif): awali baris pertama dengan "[Umum]", jawab tetap ringkas dengan bahasa mahasiswa yang profesional menggunakan teori umum yang relevan, dan JANGAN PERNAH mengarang angka atau hasil penelitian.
"""
    return prompt, len(konteks), mode


class QAAssistantApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Q&A Assistant Final (F8: Rekam/Jawab | F9: Batal)")
        self.root.geometry("520x400+30+30")
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.92)
        self.root.configure(bg="#18181b")

        self.running = True
        self.is_recording = False
        self.session_id = 0
        self.frames = []
        self.record_start_time = 0.0
        self.lock = threading.Lock()
        self.sample_rate = 48000
        self.channels = 2
        self.max_frames = int(MAX_RECORD_SECONDS * self.sample_rate / 1024)

        self.use_txt_var = tk.BooleanVar(value=(DEFAULT_USE_TXT and bool(MATERI_TXT)))
        self.use_pdf_var = tk.BooleanVar(value=(DEFAULT_USE_PDF and bool(MATERI_PDF)))

        self._build_ui()
        self._update_mode_info()
        self._start_audio_capture()
        self._start_hotkey_listener()

    def _build_ui(self):
        top_bar = tk.Frame(self.root, bg="#27272a", pady=6, padx=8)
        top_bar.pack(side=tk.TOP, fill=tk.X)

        self.status_label = tk.Label(
            top_bar, text="● Standby (Tekan F8 saat dosen tanya)", fg="#4ade80",
            bg="#27272a", font=("Segoe UI", 9, "bold")
        )
        self.status_label.pack(side=tk.LEFT)

        self.btn_cancel = tk.Button(
            top_bar, text="Batal (F9)", command=self.cancel_recording,
            bg="#3f3f46", fg="white", relief=tk.FLAT, padx=8, font=("Segoe UI", 8)
        )
        self.btn_cancel.pack(side=tk.RIGHT, padx=(4, 0))

        self.btn_record = tk.Button(
            top_bar, text="● Mulai Rekam (F8)", command=self.toggle_record,
            bg="#2563eb", fg="white", relief=tk.FLAT, padx=10, font=("Segoe UI", 8, "bold")
        )
        self.btn_record.pack(side=tk.RIGHT)

        bottom_bar = tk.Frame(self.root, bg="#27272a", pady=5, padx=8)
        bottom_bar.pack(side=tk.BOTTOM, fill=tk.X)

        label_txt = f"TXT ({len(MATERI_TXT):,} kar)" if MATERI_TXT else "TXT (kosong)"
        self.chk_txt = tk.Checkbutton(
            bottom_bar,
            text=label_txt,
            variable=self.use_txt_var,
            command=self._update_mode_info,
            state=tk.NORMAL if MATERI_TXT else tk.DISABLED,
            bg="#27272a", fg="#e4e4e7", selectcolor="#18181b",
            activebackground="#27272a", activeforeground="white",
            disabledforeground="#71717a",
            font=("Segoe UI", 8, "bold")
        )
        self.chk_txt.pack(side=tk.LEFT)

        label_pdf = f"PDF ({JUMLAH_PDF} file, {len(MATERI_PDF):,} kar)" if MATERI_PDF else "PDF (tidak ada)"
        self.chk_pdf = tk.Checkbutton(
            bottom_bar,
            text=label_pdf,
            variable=self.use_pdf_var,
            command=self._update_mode_info,
            state=tk.NORMAL if MATERI_PDF else tk.DISABLED,
            bg="#27272a", fg="#e4e4e7", selectcolor="#18181b",
            activebackground="#27272a", activeforeground="white",
            disabledforeground="#71717a",
            font=("Segoe UI", 8, "bold")
        )
        self.chk_pdf.pack(side=tk.LEFT, padx=(10, 0))

        self.mode_info_label = tk.Label(
            bottom_bar,
            text="Mode: TXT",
            bg="#27272a", fg="#4ade80", font=("Segoe UI", 8, "bold")
        )
        self.mode_info_label.pack(side=tk.RIGHT)

        self.output_box = scrolledtext.ScrolledText(
            self.root, wrap=tk.WORD, bg="#18181b", fg="#f4f4f5",
            font=("Segoe UI", 10), relief=tk.FLAT, padx=10, pady=8,
            insertbackground="white", height=10
        )
        self.output_box.pack(fill=tk.BOTH, expand=True)
        self.output_box.insert(
            tk.END,
            f"Mode Final (Centang TXT / PDF bebas | Maks {MAX_RECORD_SECONDS} dtk):\n"
            "1. Tekan F8 saat dosen mulai bertanya.\n"
            "2. Tekan F8 lagi saat dosen selesai bicara -> langsung dijawab.\n"
            "3. Pilih sumber di bar bawah: TXT saja, PDF saja, keduanya, atau matikan semua (UMUM).\n"
            "4. Tekan F9 jika ingin membatalkan rekaman.\n"
        )
        self.output_box.config(state=tk.DISABLED)

    def _update_mode_info(self):
        use_txt = self.use_txt_var.get() and bool(MATERI_TXT)
        use_pdf = self.use_pdf_var.get() and bool(MATERI_PDF)

        if use_txt and use_pdf:
            mode, color = "TXT+PDF", "#facc15"
        elif use_txt:
            mode, color = "TXT", "#4ade80"
        elif use_pdf:
            mode, color = "PDF", "#38bdf8"
        else:
            mode, color = "UMUM", "#a1a1aa"

        self.mode_info_label.config(text=f"Mode: {mode}", fg=color)

    def _start_hotkey_listener(self):
        def on_press(key):
            if not self.running:
                return
            if key == keyboard.Key.f8:
                self.root.after(0, self.toggle_record)
            elif key == keyboard.Key.f9:
                self.root.after(0, self.cancel_recording)

        self.key_listener = keyboard.Listener(on_press=on_press)
        self.key_listener.daemon = True
        self.key_listener.start()

    def set_status(self, text, color="#4ade80"):
        if self.running:
            self.root.after(0, lambda: self.status_label.config(text=text, fg=color))

    def clear_and_write(self, text):
        def _update():
            if not self.running:
                return
            self.output_box.config(state=tk.NORMAL)
            self.output_box.delete("1.0", tk.END)
            self.output_box.insert(tk.END, text)
            self.output_box.config(state=tk.DISABLED)
        self.root.after(0, _update)

    def append_text(self, text):
        def _update():
            if not self.running:
                return
            self.output_box.config(state=tk.NORMAL)
            self.output_box.insert(tk.END, text)
            self.output_box.config(state=tk.DISABLED)
        self.root.after(0, _update)

    def _save_history(self, pertanyaan, jawaban, mode):
        try:
            waktu = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(HISTORY_FILE, "a", encoding="utf-8") as f:
                f.write(f"[{waktu}] Mode: {mode}\n")
                f.write(f"Pertanyaan: {pertanyaan}\n")
                f.write(f"Jawaban:\n{jawaban.strip()}\n")
                f.write("-" * 50 + "\n")
        except Exception as e:
            print(f"[WARN] Gagal menyimpan riwayat: {e}")

    def _update_timer(self):
        if not self.running:
            return

        with self.lock:
            recording = self.is_recording
            elapsed = min(int(time.time() - self.record_start_time), MAX_RECORD_SECONDS)
            is_full = len(self.frames) >= self.max_frames

        if not recording:
            return

        if is_full:
            self.status_label.config(
                text=f"⚠ Penuh ({MAX_RECORD_SECONDS} dtk) — Tekan F8 u/ Jawab",
                fg="#f87171"
            )
        else:
            color = "#facc15" if elapsed >= MAX_RECORD_SECONDS - 15 else "#38bdf8"
            self.status_label.config(
                text=f"🎙 Merekam... {elapsed} / {MAX_RECORD_SECONDS} dtk",
                fg=color
            )
            self.root.after(250, self._update_timer)

    def toggle_record(self):
        audio_frames = None
        req_session_id = -1
        pakai_txt = self.use_txt_var.get()
        pakai_pdf = self.use_pdf_var.get()

        with self.lock:
            if not self.is_recording:
                self.session_id += 1
                self.frames = []
                self.is_recording = True
                self.record_start_time = time.time()
                started = True
            else:
                self.is_recording = False
                self.session_id += 1
                req_session_id = self.session_id
                audio_frames = self.frames.copy()
                self.frames = []
                started = False

        if started:
            self.btn_record.config(text="⏹ Stop & Jawab (F8)", bg="#dc2626")
            self._update_timer()
        else:
            self.btn_record.config(text="● Mulai Rekam (F8)", bg="#2563eb")
            if audio_frames:
                threading.Thread(
                    target=self._process_audio,
                    args=(audio_frames, req_session_id, pakai_txt, pakai_pdf),
                    daemon=True
                ).start()
            else:
                self.set_status("● Standby (Tidak ada suara terekam)", "#facc15")

    def cancel_recording(self):
        with self.lock:
            self.is_recording = False
            self.session_id += 1
            self.frames = []

        self.btn_record.config(text="● Mulai Rekam (F8)", bg="#2563eb")
        self.set_status("● Dibatalkan — Standby (Tekan F8)", "#facc15")

    def _audio_callback(self, in_data, frame_count, time_info, status):
        if not self.running:
            return (None, pyaudio.paComplete)

        with self.lock:
            if self.is_recording and len(self.frames) < self.max_frames:
                self.frames.append(in_data)

        return (None, pyaudio.paContinue)

    def _start_audio_capture(self):
        self.p = pyaudio.PyAudio()
        try:
            wasapi_info = self.p.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = self.p.get_device_info_by_index(wasapi_info["defaultOutputDevice"])

            if not default_speakers["isLoopbackDevice"]:
                for loopback in self.p.get_loopback_device_info_generator():
                    if default_speakers["name"] in loopback["name"]:
                        default_speakers = loopback
                        break

            self.sample_rate = int(default_speakers["defaultSampleRate"])
            self.channels = default_speakers["maxInputChannels"]
            self.max_frames = int(MAX_RECORD_SECONDS * self.sample_rate / 1024)
            print(
                f"[INFO] Audio aktif: {default_speakers['name']} "
                f"({self.sample_rate}Hz, {self.channels}ch, maks {MAX_RECORD_SECONDS} dtk)"
            )

            self.stream = self.p.open(
                format=pyaudio.paInt16,
                channels=self.channels,
                rate=self.sample_rate,
                input=True,
                input_device_index=default_speakers["index"],
                frames_per_buffer=1024,
                stream_callback=self._audio_callback,
            )
            self.stream.start_stream()

        except Exception as e:
            self.clear_and_write(f"Gagal membuka speaker loopback:\n{e}")

    def _frames_to_pcm16k(self, frames):
        raw = np.frombuffer(b"".join(frames), dtype=np.int16)
        if self.channels > 1:
            trim = len(raw) - (len(raw) % self.channels)
            mono = raw[:trim].reshape(-1, self.channels).mean(axis=1)
        else:
            mono = raw.astype(np.float32)

        if self.sample_rate != TARGET_SAMPLE_RATE and len(mono) > 0:
            num_samples = int(len(mono) * TARGET_SAMPLE_RATE / self.sample_rate)
            x_old = np.linspace(0, 1, len(mono))
            x_new = np.linspace(0, 1, num_samples)
            mono = np.interp(x_new, x_old, mono)

        return np.clip(mono, -32768, 32767).astype(np.int16).tobytes()

    def _transcribe_chunk(self, chunk_bytes):
        rec = sr.Recognizer()
        audio_data = sr.AudioData(chunk_bytes, TARGET_SAMPLE_RATE, 2)
        try:
            return rec.recognize_google(audio_data, language="id-ID")
        except sr.UnknownValueError:
            return ""

    def _is_session_active(self, req_session_id):
        with self.lock:
            return self.running and (self.session_id == req_session_id)

    def _process_audio(self, frames, req_session_id, pakai_txt, pakai_pdf):
        t0 = time.time()
        self.set_status("⚡ Mengubah suara ke teks...", "#38bdf8")

        pcm_bytes = self._frames_to_pcm16k(frames)
        bytes_per_sec = TARGET_SAMPLE_RATE * 2
        durasi = len(pcm_bytes) / bytes_per_sec
        if durasi < 0.4:
            self.set_status("● Rekaman terlalu pendek — Standby (F8)", "#facc15")
            return

        chunk_bytes_size = CHUNK_SECONDS * bytes_per_sec
        min_chunk_bytes = int(0.4 * bytes_per_sec)
        chunks = [
            pcm_bytes[i:i + chunk_bytes_size]
            for i in range(0, len(pcm_bytes), chunk_bytes_size)
            if len(pcm_bytes[i:i + chunk_bytes_size]) >= min_chunk_bytes
        ]

        try:
            if len(chunks) == 1:
                pertanyaan = self._transcribe_chunk(chunks[0]).strip()
            else:
                self.set_status(f"⚡ Transkrip paralel ({len(chunks)} bagian)...", "#38bdf8")
                with ThreadPoolExecutor(max_workers=min(4, len(chunks))) as executor:
                    hasil_chunks = list(executor.map(self._transcribe_chunk, chunks))
                pertanyaan = " ".join(t for t in hasil_chunks if t).strip()
        except Exception as e:
            if self._is_session_active(req_session_id):
                self.clear_and_write(f"Gagal transkrip suara:\n{e}")
                self.set_status("● Error Transkrip — Standby (F8)", "#f87171")
            return

        if not self._is_session_active(req_session_id):
            return

        if not pertanyaan:
            self.set_status("● Suara tidak terbaca — Coba rekam lagi (F8)", "#facc15")
            return

        system_prompt, total_kar, mode = buat_system_prompt(pakai_txt, pakai_pdf)
        t_stt = time.time() - t0
        print(
            f"[CEK] Mode: {mode} ({total_kar:,} kar) | Audio: {durasi:.1f} dtk | "
            f"STT: {t_stt:.2f} dtk | Teks: {pertanyaan}"
        )

        self.clear_and_write(f"[{mode}] Pertanyaan: {pertanyaan}\n\n")
        self.set_status(f"⚡ Menjawab ({mode})...", "#c084fc")

        t1 = time.time()
        full_answer = []
        try:
            response = client.models.generate_content_stream(
                model=MODEL_NAME,
                contents=f"Pertanyaan dosen: {pertanyaan}",
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.2,
                    max_output_tokens=MAX_OUTPUT_TOKENS,
                ),
            )

            first_chunk = True
            for chunk in response:
                if not self._is_session_active(req_session_id):
                    return
                if not chunk.text:
                    continue

                clean_text = chunk.text.replace("*", "").replace("#", "").replace("`", "")
                if not clean_text:
                    continue

                if first_chunk:
                    t_gem = time.time() - t1
                    print(f"[CEK] Gemini ({mode}): {t_gem:.2f} dtk | Total: {time.time() - t0:.2f} dtk")
                    first_chunk = False

                full_answer.append(clean_text)
                self.append_text(clean_text)

            if full_answer and self._is_session_active(req_session_id):
                self._save_history(pertanyaan, "".join(full_answer), mode)

        except Exception as e:
            if self._is_session_active(req_session_id):
                self.append_text(f"\nError API Gemini:\n{e}")
        finally:
            if self._is_session_active(req_session_id):
                self.set_status("● Selesai — Tekan F8 u/ pertanyaan baru", "#4ade80")

    def on_close(self):
        self.running = False
        with self.lock:
            self.session_id += 1
        try:
            if hasattr(self, "key_listener"):
                self.key_listener.stop()
            if hasattr(self, "stream"):
                self.stream.stop_stream()
                self.stream.close()
            if hasattr(self, "p"):
                self.p.terminate()
        except Exception:
            pass
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = QAAssistantApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()