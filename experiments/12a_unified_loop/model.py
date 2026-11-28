"""Experiment 12a_unified_loop: Multi-Domain S2 + B1 Option-LoRA + Continuous Re-Injection R_in.

One Qwen/Qwen2.5-0.5B checkpoint uniting:
  1. Context trunk LoRA (r=16, alpha=32, dropout=0.05) + linear b(q_t) (warm-started from P1_multi;
     frozen W_vocab: max |grad W_vocab| == 0.0).
  2. Exact 12b winner B1 Option Encoder E_opt: frozen layers 0..17 (adapter=none, no_grad) ->
     trainable disjoint Option-LoRA (r=8, alpha=16, dropout=0.05) on layers 18..23 (grad-checkpointed)
     -> frozen-base standardization -> Linear(896->256) + rel_pos MLP -> 1-layer bidirectional
     self-attention + MLP (d=256, 4 heads) -> masked attention pool -> 2-layer residual MLP (256->896)
     -> RMSNorm (gain init to W_vocab RMS) -> e_m in R^{896}.
  3. Continuous Re-Injection Adapter R_in: 2-layer residual MLP (896->896->896) + RMSNorm initialized
     to match Qwen2.5 embed_tokens.weight RMS. Silently injects R_in(e_{m*}) as a single continuous
     input embedding slot with ZERO option text, tool name, or mode tag appended to the prompt;
     gradients from S2 ChunkedS2BCELoss flow end-to-end through R_in back into E_opt.
"""
import importlib.util
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
EXP12B_MODEL_PATH = REPO_ROOT / "experiments" / "12b_biencoder_ceiling" / "model.py"


def _load_module(mod_name: str, path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_m12b = _load_module("_exp12b_model_shared", EXP12B_MODEL_PATH)
BiEncoderCeilingS2LM = _m12b.BiEncoderCeilingS2LM
chunked_s2_bce_loss = _m12b.chunked_s2_bce_loss


class ContinuousReinjectionAdapter(nn.Module):
    """R_in: maps option vector e_m in R^{896} -> continuous input embedding aligned to embed_tokens RMS."""

    def __init__(self, d: int = 896, dropout: float = 0.1, init_embed_rms: float = 0.028):
        super().__init__()
        self.d = d
        # Standardize input scale + orthogonal projection so step-0 grads flow cleanly into E_opt
        self.in_ln = nn.LayerNorm(d)
        self.in_proj = nn.Linear(d, d, bias=False)
        nn.init.orthogonal_(self.in_proj.weight)

        # 2-layer residual MLP 896 -> 896 -> 896 (zero-init output layer for clean step-0 init)
        self.mlp_ln = nn.LayerNorm(d)
        self.mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d, d),
        )
        nn.init.zeros_(self.mlp[3].weight)
        nn.init.zeros_(self.mlp[3].bias)

        # Learnable per-dim RMSNorm gain initialized to match Qwen2.5 embed_tokens.weight RMS (wd=0.0)
        self.out_gain = nn.Parameter(torch.full((d,), float(init_embed_rms), dtype=torch.float32))

    def forward(self, e_opt: torch.Tensor) -> torch.Tensor:
        """e_opt: (..., 896) -> continuous input embedding (..., 896) float32."""
        base_x = self.in_proj(self.in_ln(e_opt.float()))
        x = base_x + self.mlp(self.mlp_ln(base_x))
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        return (x / rms) * self.out_gain


class UnifiedLoopS2LM(BiEncoderCeilingS2LM):
    """12a Unified Loop model: 12b B1 architecture + ContinuousReinjectionAdapter R_in."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-0.5B",
        opt_split_layer: int = 18,
        ctx_lora_r: int = 16,
        ctx_lora_alpha: float = 32.0,
        opt_lora_r: int = 8,
        opt_lora_alpha: float = 16.0,
        lora_dropout: float = 0.05,
        head_dropout: float = 0.1,
        opt_grad_ckpt: bool = True,
        device: torch.device | str = "cuda",
    ):
        super().__init__(
            model_id=model_id,
            arm="b1_single_vec_optlora",
            opt_split_layer=opt_split_layer,
            ctx_lora_r=ctx_lora_r,
            ctx_lora_alpha=ctx_lora_alpha,
            opt_lora_r=opt_lora_r,
            opt_lora_alpha=opt_lora_alpha,
            lora_dropout=lora_dropout,
            head_dropout=head_dropout,
            opt_grad_ckpt=opt_grad_ckpt,
            device=device,
        )
        emb_w = self.base.model.embed_tokens.weight.detach().float()
        self.embed_elem_rms = float(emb_w.pow(2).mean().sqrt().item())
        self.reinj_adapter = ContinuousReinjectionAdapter(
            d=self.d, dropout=head_dropout, init_embed_rms=self.embed_elem_rms
        ).to(device=device, dtype=torch.float32)

    def reinject_vec(self, e_opt: torch.Tensor) -> torch.Tensor:
        """Map E_opt vector(s) through R_in -> continuous input embedding(s) matching embed_tokens RMS."""
        return self.reinj_adapter(e_opt)

    def hidden_from_embeds(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run context trunk directly from continuous inputs_embeds (bf16)."""
        out = self.base.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        )
        return out.last_hidden_state

    def encode_prompt_last_q(
        self,
        prompt_ids_list: list[list[int]],
        eos_id: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Batch-encode variable-length prompts under adapter_mode='ctx' -> last-token hidden q_t (B, 896)."""
        B = len(prompt_ids_list)
        lens = [len(ids) for ids in prompt_ids_list]
        max_l = max(lens)
        ids_t = torch.full((B, max_l), eos_id, dtype=torch.long, device=device)
        mask_t = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for i, ids in enumerate(prompt_ids_list):
            ids_t[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask_t[i, : len(ids)] = 1
        with self.use_adapter_mode("ctx"):
            h = self.hidden(ids_t, attention_mask=mask_t)  # (B, max_l, d) bf16
        last_idx = torch.tensor([l - 1 for l in lens], dtype=torch.long, device=device)
        return h[torch.arange(B, device=device), last_idx]  # (B, d) bf16

    def encode_option_texts_ids(
        self,
        opt_ids_list: list[list[int]],
        eos_id: int,
        device: torch.device,
        eval_batch_size: int = 128,
    ) -> torch.Tensor:
        """Batch-encode variable-length option token ID lists via E_opt (length-bucketed to avoid
        excess padding waste, exact padding mask) -> (M, 896) float32 in original order."""
        M = len(opt_ids_list)
        lens = [len(x) for x in opt_ids_list]
        max_l = max(lens)
        min_l = min(lens)
        # If lengths vary widely and batch is large, split into <=32 and >32 buckets (zero math change)
        if M >= 24 and max_l > 36 and min_l <= 32:
            short_idx = [i for i, l in enumerate(lens) if l <= 32]
            long_idx = [i for i, l in enumerate(lens) if l > 32]
            if short_idx and long_idx:
                e_short = self.encode_option_texts_ids([opt_ids_list[i] for i in short_idx], eos_id, device, eval_batch_size)
                e_long = self.encode_option_texts_ids([opt_ids_list[i] for i in long_idx], eos_id, device, eval_batch_size)
                out = torch.empty((M, self.d), dtype=e_short.dtype, device=device)
                out[torch.tensor(short_idx, dtype=torch.long, device=device)] = e_short
                out[torch.tensor(long_idx, dtype=torch.long, device=device)] = e_long
                return out

        arr = torch.full((M, max_l), eos_id, dtype=torch.long, device=device)
        mask = torch.zeros((M, max_l), dtype=torch.bool, device=device)
        for i, ids in enumerate(opt_ids_list):
            arr[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
            mask[i, : len(ids)] = True
        return self.encode_options(arr, opt_mask=mask, eval_batch_size=eval_batch_size)

    def reinjection_s2_loss(
        self,
        prompt_ids_list: list[list[int]],
        target_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        device: torch.device,
        chunk_size: int = 128,
    ) -> torch.Tensor:
        """Compute exact S2 ChunkedS2BCELoss on target tokens y_{1:T} conditioned on:
             [Embed(x_{1:t}); reinj_vec; Embed(y_{1:T-1})]   (when reinj_vec is Tensor of shape (d,))
          or [Embed(x_{1:t}); Embed(y_{1:T-1})]              (when reinj_vec is None: plain prose).

        ZERO option text / tool name / mode tag is ever appended. Gradients flow end-to-end
        through reinj_vec -> R_in -> E_opt.
        """
        B = len(prompt_ids_list)
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype

        seq_embs = []
        pred_starts = []
        target_lens = []

        for i in range(B):
            p_ids = torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device)
            t_ids = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
            with torch.no_grad():
                e_x = emb_layer(p_ids)  # (Lx, d) bf16, frozen
                e_y_in = emb_layer(t_ids[:-1]) if len(t_ids) > 1 else torch.empty((0, self.d), dtype=w_dtype, device=device)
            rv = reinj_vecs[i]
            if rv is not None:
                seq_i = torch.cat([e_x, rv.to(w_dtype).unsqueeze(0), e_y_in], dim=0)
                pred_starts.append(len(p_ids))  # slot Lx (the R_in slot!) predicts y_1
            else:
                seq_i = torch.cat([e_x, e_y_in], dim=0)
                pred_starts.append(len(p_ids) - 1)  # last prompt token predicts y_1
            seq_embs.append(seq_i)
            target_lens.append(len(t_ids))

        max_len = max(s.shape[0] for s in seq_embs)
        padded = torch.zeros((B, max_len, self.d), dtype=w_dtype, device=device)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for i, seq_i in enumerate(seq_embs):
            L_i = seq_i.shape[0]
            padded[i, :L_i] = seq_i
            attn_mask[i, :L_i] = 1

        with self.use_adapter_mode("ctx"):
            h_all = self.hidden_from_embeds(padded, attention_mask=attn_mask)  # (B, max_len, d) bf16

        # Compute exact per-example mean S2 BCE so short targets (e.g. REFUSE_ABSTAIN ~9 tok)
        # receive exact equal 1/B weight alongside longer targets (~45 tok).
        ex_losses = []
        for i in range(B):
            st = pred_starts[i]
            tl = target_lens[i]
            q_i = h_all[i, st : st + tl]  # (tl, d) bf16
            y_i = torch.tensor(target_ids_list[i], dtype=torch.long, device=device)
            b_i = self.context_bias(q_i)  # (tl,) fp32
            ex_losses.append(chunked_s2_bce_loss(q_i, b_i, y_i, self.w_vocab, chunk_size=chunk_size))
        return sum(ex_losses) / float(B)

    @torch.no_grad()
    def reinjection_s2_nll(
        self,
        prompt_ids: list[int],
        target_ids: list[int],
        reinj_vec: torch.Tensor | None,
        device: torch.device,
        chunk_size: int = 128,
    ) -> tuple[float, float]:
        """Compute exact normalized S2 NLL and mean E[sum p] over target_ids for one example."""
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        p_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        t_t = torch.tensor(target_ids, dtype=torch.long, device=device)
        e_x = emb_layer(p_t)
        e_y_in = emb_layer(t_t[:-1]) if len(t_t) > 1 else torch.empty((0, self.d), dtype=w_dtype, device=device)
        if reinj_vec is not None:
            seq = torch.cat([e_x, reinj_vec.to(w_dtype).unsqueeze(0), e_y_in], dim=0).unsqueeze(0)
            st = len(prompt_ids)
        else:
            seq = torch.cat([e_x, e_y_in], dim=0).unsqueeze(0)
            st = len(prompt_ids) - 1
        with self.use_adapter_mode("ctx"):
            h = self.hidden_from_embeds(seq)[0, st : st + len(target_ids)]
        b = self.context_bias(h).float()
        nll_sum = 0.0
        ps_sum = 0.0
        n_tok = len(target_ids)
        for i in range(0, n_tok, chunk_size):
            j = min(n_tok, i + chunk_size)
            lg = F.linear(h[i:j], self.w_vocab).float() + b[i:j].unsqueeze(1)
            yc = t_t[i:j]
            log_py = F.logsigmoid(lg.gather(1, yc.unsqueeze(1)).squeeze(1)).double()
            p_sum = torch.sigmoid(lg).double().sum(dim=-1)
            nll_sum += (torch.log(p_sum + 1e-12) - log_py).sum().item()
            ps_sum += p_sum.sum().item()
        return nll_sum / n_tok, ps_sum / n_tok

    @torch.no_grad()
    def generate_with_reinjection(
        self,
        prompt_ids: list[int],
        reinj_vec: torch.Tensor | None,
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        collect_sum_p_steps: int = 0,
    ) -> tuple[list[int], list[float]]:
        """Greedy S2 autoregressive rollout using KV cache (past_key_values) right after optional R_in slot.

        Returns (generated_token_ids_excluding_eos, sum_p_per_step_up_to_collect_steps).
        """
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        p_t = torch.tensor(prompt_ids, dtype=torch.long, device=device)
        e_x = emb_layer(p_t)
        if reinj_vec is not None:
            init_emb = torch.cat([e_x, reinj_vec.to(w_dtype).unsqueeze(0)], dim=0).unsqueeze(0)
        else:
            init_emb = e_x.unsqueeze(0)

        gen_ids: list[int] = []
        sum_ps: list[float] = []
        with self.use_adapter_mode("ctx"):
            out = self.base.model(inputs_embeds=init_emb, use_cache=True)
            past = out.past_key_values
            q = out.last_hidden_state[0, -1]  # (d,) bf16

            for step in range(max_new_tokens):
                lg_raw = F.linear(q, self.w_vocab).float()  # (V,)
                if step < collect_sum_p_steps:
                    b_q = float(self.context_bias(q.unsqueeze(0)).item())
                    ps = float(torch.sigmoid(lg_raw + b_q).double().sum().item())
                    sum_ps.append(ps)
                # Note: sigmoid(lg_raw + b_q) is strictly monotonic in lg_raw -> exact greedy S2 argmax!
                nxt = int(lg_raw.argmax().item())
                if nxt == eos_id:
                    break
                gen_ids.append(nxt)
                nxt_emb = emb_layer(torch.tensor([[nxt]], dtype=torch.long, device=device))
                out = self.base.model(inputs_embeds=nxt_emb, past_key_values=past, use_cache=True)
                past = out.past_key_values
                q = out.last_hidden_state[0, -1]

        return gen_ids, sum_ps

    @torch.no_grad()
    def generate_batch_with_reinjection(
        self,
        prompt_ids_list: list[list[int]],
        reinj_vecs: list[torch.Tensor | None],
        eos_id: int,
        device: torch.device,
        max_new_tokens: int = 64,
        collect_sum_p_mask: list[bool] | None = None,
        collect_sum_p_steps: int = 32,
        batch_size: int = 32,
    ) -> tuple[list[list[int]], list[float]]:
        """Fast left-padded batched greedy S2 rollout with KV cache (~15-20x faster than unbatched).

        Returns (list of generated token ID lists excluding EOS, flat list of post-reinj E[sum p]).
        """
        emb_layer = self.base.model.embed_tokens
        w_dtype = emb_layer.weight.dtype
        N = len(prompt_ids_list)
        all_gen: list[list[int]] = [[] for _ in range(N)]
        all_sum_p: list[float] = []

        for s in range(0, N, batch_size):
            e = min(N, s + batch_size)
            B = e - s
            seqs = []
            for i in range(s, e):
                p_t = torch.tensor(prompt_ids_list[i], dtype=torch.long, device=device)
                e_x = emb_layer(p_t)
                rv = reinj_vecs[i]
                if rv is not None:
                    seqs.append(torch.cat([e_x, rv.to(w_dtype).unsqueeze(0)], dim=0))
                else:
                    seqs.append(e_x)

            lens = [sq.shape[0] for sq in seqs]
            max_l = max(lens)
            # Left-pad so the last column (-1) is ALWAYS the active generation position for every row!
            init_emb = torch.zeros((B, max_l, self.d), dtype=w_dtype, device=device)
            attn_mask = torch.zeros((B, max_l), dtype=torch.long, device=device)
            pos_ids = torch.zeros((B, max_l), dtype=torch.long, device=device)
            for bi, sq in enumerate(seqs):
                L_i = sq.shape[0]
                pad = max_l - L_i
                init_emb[bi, pad:] = sq
                attn_mask[bi, pad:] = 1
                pos_ids[bi, pad:] = torch.arange(L_i, dtype=torch.long, device=device)

            cur_pos = torch.tensor(lens, dtype=torch.long, device=device).unsqueeze(1)  # (B, 1)
            finished = torch.zeros(B, dtype=torch.bool, device=device)
            col_flags = (
                [bool(collect_sum_p_mask[i]) for i in range(s, e)]
                if collect_sum_p_mask is not None
                else [False] * B
            )
            any_collect = any(col_flags)
            col_tensor = torch.tensor(col_flags, dtype=torch.bool, device=device)

            with self.use_adapter_mode("ctx"):
                out = self.base.model(
                    inputs_embeds=init_emb,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=True,
                )
                past = out.past_key_values
                q = out.last_hidden_state[:, -1, :]  # (B, d) bf16

                for step in range(max_new_tokens):
                    lg_raw = F.linear(q, self.w_vocab).float()  # (B, V)
                    if any_collect and step < collect_sum_p_steps:
                        active_col = col_tensor & (~finished)
                        if active_col.any():
                            b_q = self.context_bias(q[active_col]).float()
                            ps_b = torch.sigmoid(lg_raw[active_col] + b_q.unsqueeze(1)).double().sum(dim=-1)
                            all_sum_p.extend(ps_b.cpu().tolist())

                    nxt = lg_raw.argmax(dim=-1)  # (B,)
                    nxt_cpu = nxt.cpu().tolist()
                    fin_cpu = finished.cpu().tolist()
                    for bi in range(B):
                        if not fin_cpu[bi]:
                            if nxt_cpu[bi] == eos_id:
                                finished[bi] = True
                            else:
                                all_gen[s + bi].append(nxt_cpu[bi])
                    if finished.all():
                        break

                    nxt_in = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
                    nxt_emb = emb_layer(nxt_in.unsqueeze(1))  # (B, 1, d)
                    attn_mask = torch.cat(
                        [attn_mask, torch.ones((B, 1), dtype=torch.long, device=device)], dim=1
                    )
                    out = self.base.model(
                        inputs_embeds=nxt_emb,
                        attention_mask=attn_mask,
                        position_ids=cur_pos,
                        past_key_values=past,
                        use_cache=True,
                    )
                    past = out.past_key_values
                    q = out.last_hidden_state[:, -1, :]
                    cur_pos = cur_pos + 1

        return all_gen, all_sum_p

    def optimizer_param_groups(
        self,
        trunk_lr: float = 5e-5,
        opt_lr: float = 1.5e-4,
        scalar_lr: float = 5e-3,
    ) -> tuple[list[dict], dict]:
        """AdamW param groups:
          - Context trunk LoRA + b_head at trunk_lr (5e-5)
          - Option-LoRA + E_opt bidir + B1 head + R_in adapter at opt_lr (1.5e-4)
          - 0D scalar b_opt at scalar_lr (5e-3, wd=0.0)
          - wd=0.01 on >=2D matrices (excluding b_head), wd=0.0 on all 1D/0D/bias/gain/scalar params.
        """
        trunk_decay, trunk_nodecay, opt_decay, opt_nodecay, opt_scalars = [], [], [], [], []
        counts = {
            "ctx_lora": 0,
            "b_head": 0,
            "opt_lora": 0,
            "opt_bi": 0,
            "opt_head": 0,
            "reinj_adapter": 0,
        }
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_trunk = n.endswith(".lora_A") or n.endswith(".lora_B") or n.startswith("b_head.")
            is_decay = (p.ndim >= 2) and (not n.startswith("b_head."))
            if is_trunk:
                (trunk_decay if is_decay else trunk_nodecay).append(p)
                if n.startswith("b_head."):
                    counts["b_head"] += p.numel()
                else:
                    counts["ctx_lora"] += p.numel()
            else:
                if p.ndim == 0 and n.startswith("opt_head."):
                    opt_scalars.append(p)
                else:
                    (opt_decay if is_decay else opt_nodecay).append(p)
                if "opt_lora_" in n:
                    counts["opt_lora"] += p.numel()
                elif n.startswith("opt_bi."):
                    counts["opt_bi"] += p.numel()
                elif n.startswith("reinj_adapter."):
                    counts["reinj_adapter"] += p.numel()
                else:
                    counts["opt_head"] += p.numel()

        groups = []
        if trunk_decay:
            groups.append({"params": trunk_decay, "lr": trunk_lr, "weight_decay": 0.01})
        if trunk_nodecay:
            groups.append({"params": trunk_nodecay, "lr": trunk_lr, "weight_decay": 0.0})
        if opt_decay:
            groups.append({"params": opt_decay, "lr": opt_lr, "weight_decay": 0.01})
        if opt_nodecay:
            groups.append({"params": opt_nodecay, "lr": opt_lr, "weight_decay": 0.0})
        if opt_scalars:
            groups.append({"params": opt_scalars, "lr": scalar_lr, "weight_decay": 0.0})

        counts["total_trainable"] = sum(counts.values())
        counts["total_base"] = sum(p.numel() for p in self.base.parameters() if not p.requires_grad)
        counts["decay_params"] = sum(p.numel() for p in trunk_decay + opt_decay)
        counts["nodecay_params"] = sum(p.numel() for p in trunk_nodecay + opt_nodecay + opt_scalars)
        return groups, counts
