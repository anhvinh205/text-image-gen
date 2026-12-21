# Hướng Dẫn Chạy Train Trên Google Colab & Đưa Lên GitHub Xin Việc

Tài liệu này hướng dẫn từng bước từ lúc đẩy code lên GitHub, chạy train tối ưu trên **Google Colab (G4 96GB / A100 40GB / L4 24GB)**, thu thập biểu đồ thực nghiệm cho `README.md` đến cách viết vào CV xin việc Fresher / Intern.

---

## Bước 1: Đưa dự án lên GitHub cá nhân

Mở PowerShell tại thư mục dự án `C:\latent-flow-matching`:

```powershell
cd C:\latent-flow-matching
git init
git add .
git commit -m "feat: implement Latent OT-CFM DiT with iso-NFE solvers and DDPM baseline"
git branch -M main
git remote add origin https://github.com/<USERNAME_CUA_BAN>/latent-flow-matching.git
git push -u origin main
```
> Ngay sau khi push, tab **Actions** trên GitHub sẽ tự động chạy `ruff` + `pytest` và hiện tích xanh CI.

---

## Bước 2: Chạy Train trên Google Colab (Tiết kiệm Compute Units tối đa)

1. Truy cập [Google Colab](https://colab.research.google.com/), chọn **Upload** và tải file `notebooks/Colab_Train_and_Benchmark.ipynb` lên.
2. **Giai đoạn kiểm tra kết nối (5 phút đầu):**
   - Vào **Thời gian chạy (Runtime) -> Đổi loại thời gian chạy -> Chọn `GPU L4` hoặc `GPU T4`**.
   - Điền link `REPO_URL` GitHub của bạn vào **Cell 3** (hoặc nén thư mục thành `latent-flow-matching.zip` rồi upload lên `/content/`).
   - Chạy **Cell 1 -> Cell 4** để mount Google Drive và thấy `pytest` báo **PASSED** 100%.
3. **Giai đoạn Precompute & Train chính thức (Bật vũ khí mạnh nhất):**
   - Đổi loại thời gian chạy sang **`GPU G4` (96GB VRAM Blackwell)** hoặc **`GPU A100` (40GB VRAM)**.
   - **Chạy Cell 5 (`precompute_latents.py`):** Mất khoảng **6–10 phút** để nén toàn bộ 30,000 ảnh mặt người HD `Ryan-sjtu/celebahq-caption` qua SD-VAE và lưu file `train_cache.pt` (~480 MB) + `val_cache.pt` (~125 MB) thẳng vào **Google Drive**. Từ lần sau trở đi Cell 5 sẽ tự nhận diện file trên Drive và không bao giờ phải chạy lại.
   - **Chạy Cell 6 (Train `DiT-S/2` với OT-CFM):**
     - Mất khoảng **1.5 – 2.5 giờ** trên G4 / A100 cho `60,000 steps` (`batch_size=256`, `bf16`, `torch.compile`).
     - Cứ mỗi `5,000 steps`, mô hình tự lưu ảnh sinh thử vào `Google Drive/latent_flow_dit/outputs/dit_small_cfm/samples/step_XXXXXX.png` và lưu checkpoint `latest.pt` + `best.pt`.
     - **Nếu Colab rớt mạng giữa chừng:** Chỉ cần mở lại notebook, chạy Cell 2, 3, 5, 6 — cờ `--resume auto` sẽ tự động đọc `latest.pt` từ Google Drive và train tiếp đúng step đang dở!
   - *(Tùy chọn nâng cấp nếu dư Compute Units trên GPU G4 96GB)*: Bạn có thể đổi `--config configs/dit_base_cfm.yaml` để train bản **DiT-B/2 (~155M tham số)** cho ảnh chân dung cực kỳ sắc nét.
4. **Giai đoạn làm Ablation Study & Xuất hình cho README (Điểm ăn tiền nhất khi phỏng vấn):**
   - **Chạy Cell 7:** Train baseline **DDPM** trên đúng kiến trúc `DiT-S/2` và cùng bộ cache (`~1.5 - 2.5 giờ` trên G4/A100).
   - **Chạy Cell 8 (`benchmark.py`):** Tự động chấm **FID**, **CLIP-Score**, **Latency (ms/ảnh)** ở các mức **Iso-NFE = 5, 10, 20, 50** giữa `OT-CFM (Euler / Heun / RK4)` và `DDPM (DDIM)`.
   - **Chạy Cell 9 (`infer.py --save-gif` & `gradio_app.py --share`):** Xuất ảnh động `.gif` quá trình biến đổi từ nhiễu trắng thành khuôn mặt theo thời gian liên tục $t: 0 \rightarrow 1$ và mở đường link Web Demo công khai!

---

## Bước 3: Hoàn thiện GitHub Repo trước khi gửi CV

Tải các file sau từ thư mục `Google Drive/latent_flow_dit/results/` về thư mục `assets/` trong repo của bạn và gắn lên đầu `README.md`:
1. `trajectory_heun_nfe20.gif` (ảnh GIF biến đổi noise -> ảnh nét đặt ngay đầu README).
2. `iso_nfe_visual_comparison.png` (lưới ảnh so sánh trực quan 5, 10, 20, 50 NFE giữa OT-CFM và DDPM).
3. `fid_vs_nfe.png` & `clip_vs_nfe.png` (2 biểu đồ định lượng).
4. Copy bảng số liệu trong `benchmark_table.md` dán đè vào bảng mẫu trong `README.md`.
5. *(Khuyên làm)*: Upload file `best.pt` lên Hugging Face Model Hub và deploy `app/gradio_app.py` lên **Hugging Face Spaces** để nhà tuyển dụng bấm dùng thử trực tiếp trên trình duyệt.

---

## Gợi ý 3 gạch đầu dòng đưa vào CV (đã điền sẵn SỐ LIỆU THẬT của bạn)

> **LatentFlow-DiT — Text-to-Image Latent Optimal-Transport Flow Matching** | *PyTorch, DiT, SD-VAE, CLIP, Gradio*
> - Architected and trained from scratch a **38M-parameter Diffusion Transformer (`DiT-S/2`)** with **7-gate AdaLN-Zero** and **Multi-Head CLIP Cross-Attention** in SD-VAE latent space on 30,000 CelebA-HQ $256\times256$ image-caption pairs using **Minibatch Optimal-Transport Conditional Flow Matching (OT-CFM)** and **SD3 Logit-Normal** timestep sampling.
> - Engineered a `BF16` + `torch.compile` single-GPU training pipeline with precomputed FP16 VAE posterior moments (~490 MB RAM-resident cache) and automated EMA validation early-stopping (`best.pt` at Step 17.5k), reaching **5.1–6.2 it/s** on A100.
> - Conducted a strictly controlled **Iso-NFE ablation** (`Euler`, `Heun`, `RK4` vs. an identical `DDPM/DDIM` baseline) across 500 held-out validation pairs: **OT-CFM (Heun)** achieved **6.8× lower FID at 5 NFE** (`44.34` vs. `302.11`, CLIP `21.68` vs. `15.49`) and reached **41.98 FID at 20 NFE** (`23.3 ms/img`), outperforming **50-NFE DDIM** (`53.03` FID) at **2.1× faster inference**.
