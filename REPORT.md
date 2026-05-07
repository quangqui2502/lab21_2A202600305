# Lab 21 — Evaluation Report

**Học viên**: Trần Quang Quí — 2A202600305
**Ngày nộp**: 2026-05-08
**Submission option**: B (GitHub + HuggingFace Hub)

---

## 1. Setup

- **Base model**: `unsloth/Qwen2.5-3B-bnb-4bit` (Qwen2.5 3B, quantize 4-bit NF4 — QLoRA)
- **Dataset**: `5CD-AI/Vietnamese-alpaca-gpt4-gg-translated`, 200 samples (180 train + 20 eval, seed=42)
- **max_seq_length**: 1024 (cap T4; p95 token length tính theo dataset, làm tròn lên power-of-2)
- **GPU**: Tesla T4 (Google Colab Free), 14.56 GB VRAM khả dụng
- **Framework**: Unsloth 2026.5.2 + TRL SFTTrainer + PEFT, fp16 (T4 không hỗ trợ bf16)
- **Hyperparameters chung**: 3 epochs, cosine LR schedule, lr=2e-4, warmup_ratio=0.10, effective batch size = 8 (1 × grad_accum 8), optim=`adamw_8bit`, gradient checkpointing bật, `target_modules=["q_proj","v_proj"]`
- **HF Hub link**: https://huggingface.co/quangqui2502/qwen2.5-3b-vi-lab21-r16
- **Training cost**: ~$0.07 (~11.9 phút tổng cộng @ ~$0.35/hr T4)

---

## 2. Rank Experiment Results

| Rank | Alpha | Trainable Params | % of Total | Train Time | Peak VRAM | Eval Loss | Perplexity |
|------|-------|------------------|-----------|-----------|-----------|-----------|------------|
| 8    | 16    | 1,843,200        | 0.06%     | 3.90 min  | 7.22 GB   | 1.5577    | 4.75       |
| 16   | 32    | 3,686,400        | 0.12%     | 4.20 min  | 6.62 GB   | 1.5161    | 4.55       |
| 64   | 128   | 14,745,600       | 0.48%     | 3.85 min  | 8.00 GB   | 1.4768    | **4.38**   |
| Base | -     | -                | -         | -         | -         | ~1.78 (ước lượng) | ~5.93 |

**Quan sát chính**:
- Tăng rank từ 8 → 16: perplexity giảm 0.20 (4.75 → 4.55) với 2× số params.
- Tăng rank từ 16 → 64: perplexity chỉ giảm 0.18 (4.55 → 4.38) dù 4× số params.
- **Diminishing returns** rõ rệt: ROI giảm dần khi tăng rank vượt qua r=16.

---

## 3. Loss Curve Analysis

[Đính kèm `loss_curve.png` — biểu đồ training loss của baseline r=16]

**Quan sát**:
- Training loss giảm đều từ ~2.0 xuống ~1.5 qua 3 epochs (69 steps), đường cong khá mượt — dấu hiệu tốt cho thấy learning rate phù hợp.
- **Không có dấu hiệu overfitting rõ rệt** trong phạm vi 3 epochs với 180 train samples: loss giảm liên tục, không có hiện tượng plateau hay tăng ngược trở lại.
- Trên T4, eval-during-training bị tắt để tiết kiệm VRAM, nên chỉ có train loss curve. Eval loss được tính 1 lần sau khi train xong (1.5161 cho r=16) — gần với train loss cuối → không overfitting.
- Với dataset chỉ 200 samples, 3 epochs là an toàn; đẩy lên 5+ epochs có thể bắt đầu gặp overfitting.

---

## 4. Qualitative Comparison (5 examples)

### Example 1 — Conceptual explanation
**Prompt**: Giải thích khái niệm machine learning cho người mới bắt đầu.
**Base**: "Machine learning là một phân khúc của trí tuệ nhân tạo, nó tập trung vào việc thiết lập các mô hình máy móc để học tập từ dữ liệu..."
**Fine-tuned (r=16)**: "Machine learning là một bộ môn công nghệ máy tính dựa trên việc học tập và cải thiện các dự đoán dựa trên dữ liệu mà không có sự hướng dẫn trực tiếp từ người dùng. Nó là một phần của AI..."
**Nhận xét**: **Tương đương**. FT model phrasing tự nhiên hơn một chút, ít từ Hán-Việt cứng ("phân khúc"), nhưng nội dung core tương tự.

### Example 2 — Code generation
**Prompt**: Viết đoạn code Python tính số Fibonacci thứ n.
**Base**: Code dùng đệ quy/vòng lặp, message error: `"N p..."` (cụt).
**Fine-tuned (r=16)**: Code có validation đầy đủ — `raise ValueError("Input phải là một số nguyên dương.")` cho input âm.
**Nhận xét**: **Improved**. FT model viết error handling tiếng Việt tốt hơn và code clean hơn.

### Example 3 — Listing format
**Prompt**: Liệt kê 5 nguyên tắc thiết kế UI/UX.
**Base**: Mô tả dài dòng, đoạn văn liền mạch.
**Fine-tuned (r=16)**: Format danh sách rõ ràng "1. Chuyển đổi: ... 2. Thích ứng: ... 3. Đơn giản: ..."
**Nhận xét**: **Improved**. FT model học được instruction-following style từ Alpaca format — output structured hơn rõ rệt.

### Example 4 — Technical knowledge (LoRA/QLoRA)
**Prompt**: Tóm tắt sự khác biệt giữa LoRA và QLoRA.
**Base**: Đúng — "LoRA (Low-Rank Adaptation) và QLoRA (Quantized LoRA)..."
**Fine-tuned (r=16)**: **Sai** — viết "LoRA (Layer-wise Adaptive Regularization Optimization)" — đây là hallucination.
**Nhận xét**: **Degraded**. Đây là minh chứng cho nguyên tắc "fine-tune KHÔNG fix knowledge gaps". Dataset 200 samples generic không có knowledge về LoRA → model bị nhiễu kiến thức nền sẵn có. **Rất quan trọng**: nếu cần knowledge cụ thể → dùng RAG, không phải fine-tune.

### Example 5 — Comparison/discrimination
**Prompt**: Phân biệt prompt engineering, RAG, và fine-tuning.
**Base**: "Prompt engineering, RAG (retrieval augmented generation), và fine-tuning là ba cách khác nhau..."
**Fine-tuned (r=16)**: "Prompt engineering, RAG và fine-tuning là ba kỹ thuật khác nhau được sử dụng trong lĩnh vực AI và tự động hóa..."
**Nhận xét**: **Tương đương**. Cả 2 phiên bản đều đúng và đầy đủ; FT model không thêm value đáng kể vì kiến thức này đã có trong base model.

---

## 5. Conclusion về Rank Trade-off

Sau experiment trên 3 ranks (8, 16, 64) với cùng dataset Vietnamese-Alpaca 200 samples và cùng hyperparameters, **rank r=16 cho ROI tốt nhất** trên use case này. Lý do: r=16 đạt perplexity 4.55 — chỉ kém r=64 (4.38) khoảng 4%, nhưng dùng ít hơn **4 lần** số trainable params (3.7M vs 14.7M) và peak VRAM thấp hơn 1.4 GB. Trong khi đó, r=8 tiết kiệm thêm params (1.8M) nhưng perplexity tệ hơn rõ rệt (4.75) — gap với r=16 lớn hơn gap r=16→r=64.

**Diminishing returns** xuất hiện ngay sau r=16: từ r=8 lên r=16 ta giảm 0.20 perplexity với chi phí thêm 1.8M params; từ r=16 lên r=64 chỉ giảm thêm 0.18 perplexity nhưng phải trả thêm 11M params và VRAM tăng 21%. Điều này khớp với khuyến nghị "standard choice" trong slide bài giảng — r=16 thường là sweet spot cho hầu hết tasks supervised fine-tuning.

**Production recommendation**: Tôi sẽ chọn **r=16** để deploy. Lý do: (1) **memory efficient** — adapter 3.7M params nhỏ hơn 4× so với r=64, dễ multi-tenant serving (1 base + N adapters trên cùng GPU); (2) **near-best quality** — perplexity chỉ kém r=64 dưới 5%, qualitative outputs gần như không phân biệt được; (3) **VRAM friendliest** — paradox là r=16 lại có peak VRAM thấp nhất do trade-off giữa optimizer states / activation memory với checkpoint frequency. Chỉ nên cân nhắc r=64 nếu dataset task-specific lớn hơn nhiều (>5000 samples) và domain phức tạp đòi hỏi capacity cao hơn — mà ngay cả khi đó, "target ALL layers với r=16" thường tốt hơn "target q+v với r=64" theo best practice 2025.

---

## 6. What I Learned

- **Fine-tune cải thiện format/style nhiều hơn knowledge**: example 3 (UI/UX listing) và example 2 (Fibonacci code) cho thấy model học được Alpaca instruction-following style rõ rệt — output structured và clean hơn. Nhưng example 4 (LoRA vs QLoRA) lộ ra điểm yếu: model fine-tuned bịa kiến thức (hallucinate "Layer-wise Adaptive Regularization Optimization") trong khi base model trả lời đúng. Đây là bài học quan trọng: **fine-tune KHÔNG fix knowledge gaps** — cần RAG cho knowledge, fine-tune cho format.
- **Diminishing returns là bằng chứng thực nghiệm rõ ràng**: tăng rank gấp 4× từ 16 lên 64 chỉ cải thiện perplexity 4%. Điều này khẳng định lý thuyết "rank thấp đủ capture domain shift" — sub-space update mà LoRA cần thực sự rất nhỏ. Bài học practical: bắt đầu với r=16 làm baseline, chỉ tăng nếu thấy underfitting rõ ràng.
- **Quan sát bất ngờ về VRAM**: r=16 lại có peak VRAM thấp nhất (6.62 GB) trong 3 ranks, trái ngược trực giác "rank cao = VRAM cao". Lý do có thể do gradient checkpointing schedule + optimizer state allocation tương tác phi-tuyến với rank. Lesson: **đo thực tế thay vì estimate** — VRAM math chỉ là gần đúng, profile trên hardware thật mới đáng tin.
