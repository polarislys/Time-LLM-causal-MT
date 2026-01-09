from math import sqrt

import torch
import torch.nn as nn

from transformers import LlamaConfig, LlamaModel, LlamaTokenizer, GPT2Config, GPT2Model, GPT2Tokenizer, BertConfig, \
    BertModel, BertTokenizer
from layers.Embed import PatchEmbedding
import transformers
from layers.StandardNorm import Normalize
from layers.CausalModule import CausalModule

transformers.logging.set_verbosity_error()


class FlattenHead(nn.Module):
    def __init__(self, n_vars, nf, target_window, head_dropout=0):
        super().__init__()
        self.n_vars = n_vars
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear(x)
        x = self.dropout(x)
        return x


class Model(nn.Module):

    def __init__(self, configs, patch_len=16, stride=8):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.pred_len = configs.pred_len
        self.seq_len = configs.seq_len
        self.d_ff = configs.d_ff
        self.top_k = 5
        self.d_llm = configs.llm_dim
        self.patch_len = configs.patch_len
        self.stride = configs.stride
        self.enc_in = configs.enc_in  # 保存变量数量

        if configs.llm_model == 'LLAMA':
            # self.llama_config = LlamaConfig.from_pretrained('/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/')
            self.llama_config = LlamaConfig.from_pretrained('huggyllama/llama-7b', cache_dir=configs.llm_cache_dir)
            self.llama_config.num_hidden_layers = configs.llm_layers
            self.llama_config.output_attentions = True
            self.llama_config.output_hidden_states = True
            try:
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.llama_config,
                    cache_dir=configs.llm_cache_dir,
                    # load_in_4bit=True
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = LlamaModel.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.llama_config,
                    cache_dir=configs.llm_cache_dir,
                    # load_in_4bit=True
                )
            try:
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir=configs.llm_cache_dir,
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = LlamaTokenizer.from_pretrained(
                    # "/mnt/alps/modelhub/pretrained_model/LLaMA/7B_hf/tokenizer.model",
                    'huggyllama/llama-7b',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir=configs.llm_cache_dir,
                )
        elif configs.llm_model == 'GPT2':
            self.gpt2_config = GPT2Config.from_pretrained('openai-community/gpt2', cache_dir=configs.llm_cache_dir)

            self.gpt2_config.num_hidden_layers = configs.llm_layers
            self.gpt2_config.output_attentions = False
            self.gpt2_config.output_hidden_states = False
            try:
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.gpt2_config,
                    cache_dir=configs.llm_cache_dir,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = GPT2Model.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.gpt2_config,
                    cache_dir=configs.llm_cache_dir,
                )

            try:
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir=configs.llm_cache_dir,
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = GPT2Tokenizer.from_pretrained(
                    'openai-community/gpt2',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir=configs.llm_cache_dir,
                )
        elif configs.llm_model == 'BERT':
            self.bert_config = BertConfig.from_pretrained('google-bert/bert-base-uncased', cache_dir=configs.llm_cache_dir)

            self.bert_config.num_hidden_layers = configs.llm_layers
            self.bert_config.output_attentions = True
            self.bert_config.output_hidden_states = True
            try:
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True,
                    config=self.bert_config,
                    cache_dir=configs.llm_cache_dir,
                )
            except EnvironmentError:  # downloads model from HF is not already done
                print("Local model files not found. Attempting to download...")
                self.llm_model = BertModel.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False,
                    config=self.bert_config,
                    cache_dir=configs.llm_cache_dir,
                )

            try:
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=True,
                    cache_dir=configs.llm_cache_dir,
                )
            except EnvironmentError:  # downloads the tokenizer from HF if not already done
                print("Local tokenizer files not found. Attempting to download them..")
                self.tokenizer = BertTokenizer.from_pretrained(
                    'google-bert/bert-base-uncased',
                    trust_remote_code=True,
                    local_files_only=False,
                    cache_dir=configs.llm_cache_dir,
                )
        else:
            raise Exception('LLM model is not defined')

        if self.tokenizer.eos_token:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        else:
            pad_token = '[PAD]'
            self.tokenizer.add_special_tokens({'pad_token': pad_token})
            self.tokenizer.pad_token = pad_token

        for param in self.llm_model.parameters():
            param.requires_grad = False
        
        # 启用GPT2的梯度检查点
        if hasattr(self.llm_model, 'gradient_checkpointing_enable'):
            self.llm_model.gradient_checkpointing_enable()

        if configs.prompt_domain:
            self.description = configs.content
        else:
            self.description = 'The Electricity Transformer Temperature (ETT) is a crucial indicator in the electric power long-term deployment.'

        self.dropout = nn.Dropout(configs.dropout)

        self.patch_embedding = PatchEmbedding(
            configs.d_model, self.patch_len, self.stride, configs.dropout)

        self.word_embeddings = self.llm_model.get_input_embeddings().weight
        self.vocab_size = self.word_embeddings.shape[0]
        self.num_tokens = 1000
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        self.reprogramming_layer = ReprogrammingLayer(configs.d_model, configs.n_heads, self.d_ff, self.d_llm)

        self.patch_nums = int((configs.seq_len - self.patch_len) / self.stride + 2)
        self.head_nf = self.d_ff * self.patch_nums

        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.output_projection = FlattenHead(configs.enc_in, self.head_nf, self.pred_len,
                                                 head_dropout=configs.dropout)
        else:
            raise NotImplementedError
        # 因果模块
        self.use_causal = getattr(configs, 'use_causal', False)
        if self.use_causal:
            self.causal_module = CausalModule(configs)
            # 因果token的数量
            self.n_causal_tokens = configs.enc_in
        self.normalize_layers = Normalize(configs.enc_in, affine=False)
        self.current_epoch = 0
        self.total_epochs = getattr(configs, 'train_epochs', 15)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        return None

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        # 1. 归一化与 NaN 清洗
        x_enc = self.normalize_layers(x_enc, 'norm')
        if torch.isnan(x_enc).any() or torch.isinf(x_enc).any():
            x_enc = torch.nan_to_num(x_enc, nan=0.0, posinf=0.0, neginf=0.0)
        B, T, N = x_enc.size()  # 直接获取，不需要任何校验
        
        # 3. 计算趋势
        trends_per_var = x_enc.diff(dim=1).mean(dim=1)  # (B, N)

        # 4. 数据扁平化 - 先用于统计特征: (B, T, N) -> (B*N, T, 1)
        x_enc_stat = x_enc.permute(0, 2, 1).contiguous().reshape(B * N, T, 1)

        # 5. 统计特征（使用 B*N, T, 1 格式）
        min_values = torch.min(x_enc_stat, dim=1)[0]
        max_values = torch.max(x_enc_stat, dim=1)[0]
        medians = torch.median(x_enc_stat, dim=1).values
        lags = self.calcute_lags(x_enc_stat)
        trends = x_enc_stat.diff(dim=1).sum(dim=1)

        # 6. 因果 Prompt
        causal_prompt_list = [""] * B
        if self.use_causal and hasattr(self, 'causal_module'):
            causal_prompt_list = self.causal_module.get_adaptive_causal_prompt_v2(trends_per_var)

        # 7. 构建 Prompt (B 个)
        prompt = []
        for b in range(B):
            min_values_str = str(min_values[b * N].tolist()[0])
            max_values_str = str(max_values[b * N].tolist()[0])
            median_values_str = str(medians[b * N].tolist()[0])
            lags_values_str = str(lags[b * N].tolist())
            causal_str = causal_prompt_list[b] if b < len(causal_prompt_list) else ""
            
            prompt_ = (
                f"<|start_prompt|>Dataset description: {self.description}"
                f"{' ' + causal_str if causal_str else ''}"
                f"Task description: forecast the next {str(self.pred_len)} steps given the previous {str(self.seq_len)} steps information; "
                "Input statistics: "
                f"min value {min_values_str}, "
                f"max value {max_values_str}, "
                f"median value {median_values_str}, "
                f"the trend of input is {'upward' if trends[b * N] > 0 else 'downward'}, "
                f"top 5 lags are : {lags_values_str}<|<end_prompt>|>"
            )
            prompt.append(prompt_)

        # 8. Tokenize
        tokenizer_out = self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=True, max_length=512)
        prompt_tokens = tokenizer_out.input_ids.to(x_enc_stat.device)
        prompt_mask = tokenizer_out.attention_mask.to(x_enc_stat.device)
        prompt_embeddings = self.llm_model.get_input_embeddings()(prompt_tokens)

        # 9. 扩展 Prompt: (B, L, D) -> (B*N, L, D)
        prompt_embeddings = prompt_embeddings.unsqueeze(1).expand(-1, N, -1, -1).reshape(B * N, -1, self.d_llm)
        prompt_mask = prompt_mask.unsqueeze(1).expand(-1, N, -1).reshape(B * N, -1)

        # 10. Reshape 给 Patch Embedding: (B*N, T, 1) -> (B*N, 1, T)
        x_enc = x_enc_stat.permute(0, 2, 1).contiguous()  # (B*N, 1, T)

        # 11. Patch Embedding
        enc_out, n_vars = self.patch_embedding(x_enc)
        enc_out = self.reprogramming_layer(enc_out, 
                                        self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0),
                                        self.mapping_layer(self.word_embeddings.permute(1, 0)).permute(1, 0))
        # enc_out: (B*N, P, D)

        # 11. 生成因果 Tokens
        causal_tokens = None
        if self.use_causal and hasattr(self, 'causal_module'):
            warmup_ratio = min(1.0, self.current_epoch / max(1, self.total_epochs * 0.5))
            causal_tokens = self.causal_module(trends_per_var, warmup_ratio=warmup_ratio)
            
            # 根据维度reshape到 (B*N, K, D)
            if causal_tokens.dim() == 4:
                # VariableAwareCausalEncoder: (B, N, K, D) -> (B*N, K, D)
                b_c, n_c, k_c, d_c = causal_tokens.shape
                causal_tokens = causal_tokens.reshape(b_c * n_c, k_c, d_c)
            elif causal_tokens.dim() == 3:
                # HierarchicalCausalEncoder: (B, K, D) -> (B*N, K, D)
                causal_tokens = causal_tokens.unsqueeze(1).expand(-1, N, -1, -1).reshape(B * N, -1, self.d_llm)

        # 12. 拼接所有输入
        patch_mask = torch.ones((B * N, enc_out.shape[1]), device=x_enc.device)
        
        if causal_tokens is not None:
            causal_mask = torch.ones((B * N, causal_tokens.shape[1]), device=x_enc.device)
            llama_enc_out = torch.cat([prompt_embeddings, causal_tokens, enc_out], dim=1)
            llama_enc_mask = torch.cat([prompt_mask, causal_mask, patch_mask], dim=1)
        else:
            llama_enc_out = torch.cat([prompt_embeddings, enc_out], dim=1)
            llama_enc_mask = torch.cat([prompt_mask, patch_mask], dim=1)
        
        # 13. NaN Check
        if torch.isnan(llama_enc_out).any():
            llama_enc_out = torch.nan_to_num(llama_enc_out, nan=0.0)

        # 14. LLM Forward
        dec_out = self.llm_model(inputs_embeds=llama_enc_out, attention_mask=llama_enc_mask).last_hidden_state
        dec_out = dec_out[:, :, :self.d_ff]

        # 15. Output Projection: (B*N, P, D) -> (B, N, pred_len)
        dec_out = torch.reshape(dec_out, (B, N, -1, dec_out.shape[-1]))

        dec_out = dec_out.permute(0, 1, 3, 2).contiguous()
        
        dec_out = self.output_projection(dec_out[:, :, :, -self.patch_nums:])
        dec_out = dec_out.permute(0, 2, 1).contiguous()
        dec_out = self.normalize_layers(dec_out, 'denorm')

        return dec_out

    def calcute_lags(self, x_enc):
        q_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        k_fft = torch.fft.rfft(x_enc.permute(0, 2, 1).contiguous(), dim=-1)
        res = q_fft * torch.conj(k_fft)
        corr = torch.fft.irfft(res, dim=-1)
        mean_value = torch.mean(corr, dim=1)
        _, lags = torch.topk(mean_value, self.top_k, dim=-1)
        return lags

    def set_epoch(self, epoch: int):
        """设置当前epoch，用于warmup控制"""
        self.current_epoch = epoch


class ReprogrammingLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_keys=None, d_llm=None, attention_dropout=0.1):
        super(ReprogrammingLayer, self).__init__()

        d_keys = d_keys or (d_model // n_heads)

        self.query_projection = nn.Linear(d_model, d_keys * n_heads)
        self.key_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.value_projection = nn.Linear(d_llm, d_keys * n_heads)
        self.out_projection = nn.Linear(d_keys * n_heads, d_llm)
        self.n_heads = n_heads
        self.dropout = nn.Dropout(attention_dropout)

    def forward(self, target_embedding, source_embedding, value_embedding):
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        target_embedding = self.query_projection(target_embedding).view(B, L, H, -1)
        source_embedding = self.key_projection(source_embedding).view(S, H, -1)
        value_embedding = self.value_projection(value_embedding).view(S, H, -1)

        out = self.reprogramming(target_embedding, source_embedding, value_embedding)

        out = out.reshape(B, L, -1)

        return self.out_projection(out)

    def reprogramming(self, target_embedding, source_embedding, value_embedding):
        B, L, H, E = target_embedding.shape

        scale = 1. / sqrt(E)

        scores = torch.einsum("blhe,she->bhls", target_embedding, source_embedding)

        A = self.dropout(torch.softmax(scale * scores, dim=-1))
        reprogramming_embedding = torch.einsum("bhls,she->blhe", A, value_embedding)

        return reprogramming_embedding
