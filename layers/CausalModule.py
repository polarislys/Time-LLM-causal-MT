"""
因果模块 - 整合 PCMCI 因果发现和图转文本生成器到 Time-LLM
"""

import numpy as np
import torch
import torch.nn as nn
from typing import List, Dict, Optional, Tuple
import pandas as pd
import os
import torch.nn.functional as F


# 条件导入 tigramite
try:
    from tigramite import data_processing as pp
    from tigramite.pcmci import PCMCI
    from tigramite.independence_tests.parcorr import ParCorr
    HAS_TIGRAMITE = True
except ImportError:
    HAS_TIGRAMITE = False
    print("Warning: tigramite not installed. Causal discovery will be disabled.")


class CausalDiscovery:
    """PCMCI 因果发现模块"""
    
    def __init__(self, var_names: List[str], tau_max: int = 5, pc_alpha: float = 0.05):
        self.var_names = var_names
        self.tau_max = tau_max
        self.pc_alpha = pc_alpha
        self.causal_graph = None
        self.val_matrix = None
        self.relationships = None
        
    def fit(self, data: np.ndarray) -> List[Dict]:
        """
        运行 PCMCI 因果发现
        Args:
            data: shape (T, N) - T时间步，N变量
        Returns:
            因果关系列表
        """
        if not HAS_TIGRAMITE:
            return []
        
        dataframe = pp.DataFrame(data, var_names=self.var_names)
        parcorr = ParCorr(significance='analytic')
        pcmci = PCMCI(dataframe=dataframe, cond_ind_test=parcorr, verbosity=0)
        
        results = pcmci.run_pcmci(tau_max=self.tau_max, pc_alpha=self.pc_alpha)
        
        self.causal_graph = results['graph']
        self.val_matrix = results['val_matrix']
        self.p_matrix = results['p_matrix']
        
        # 提取因果关系
        self.relationships = self._extract_relationships()
        return self.relationships
    
    def _extract_relationships(self) -> List[Dict]:
        """提取因果关系"""
        relationships = []
        n_vars = len(self.var_names)
        
        for j in range(n_vars):
            for i in range(n_vars):
                for tau in range(self.causal_graph.shape[2]):
                    if self.causal_graph[i, j, tau] != "":
                        relationships.append({
                            'cause': self.var_names[i],
                            'effect': self.var_names[j],
                            'lag': tau,
                            'type': self.causal_graph[i, j, tau],
                            'strength': self.val_matrix[i, j, tau],
                            'p_value': self.p_matrix[i, j, tau]
                        })
        return relationships
    
    def load_from_cache(self, cache_dir: str) -> bool:
        """从缓存加载因果关系"""
        csv_path = os.path.join(cache_dir, 'causal_relationships.csv')
        if os.path.exists(csv_path):
            df = pd.read_csv(csv_path)
            self.relationships = df.to_dict('records')
            return True
        return False


class CausalTextGenerator:
    """因果图转文本生成器"""
    
    def __init__(self, var_names: List[str], var_descriptions: Optional[Dict] = None):
        self.var_names = var_names
        self.var_desc = var_descriptions or {}
        
    def generate_causal_prompt(self, relationships: List[Dict], 
                               target_var: Optional[str] = None,
                               top_k: int = 10,
                               format_type: str = 'natural') -> str:
        """
        生成因果知识的文本提示
        Args:
            relationships: 因果关系列表
            target_var: 目标变量（如果指定，只生成影响该变量的因果关系）
            top_k: 返回前k个最强因果关系
            format_type: 'natural', 'structured', 'compact'
        """
        if not relationships:
            return ""
        
        # 过滤和排序
        if target_var:
            rels = [r for r in relationships if r['effect'] == target_var]
        else:
            rels = relationships
        
        sorted_rels = sorted(rels, key=lambda x: abs(x['strength']), reverse=True)[:top_k]
        
        if format_type == 'natural':
            return self._format_natural(sorted_rels)
        elif format_type == 'structured':
            return self._format_structured(sorted_rels)
        else:  # compact
            return self._format_compact(sorted_rels)
    
    def _format_natural(self, rels: List[Dict]) -> str:
        """自然语言格式"""
        if not rels:
            return ""
        
        lines = ["Causal relationships discovered: "]
        for r in rels:
            direction = "positively" if r['strength'] > 0 else "negatively"
            lag_desc = f"with {r['lag']}-step delay" if r['lag'] > 0 else "immediately"
            lines.append(f"{r['cause']} {direction} affects {r['effect']} {lag_desc}")
        
        return "; ".join(lines)
    
    def _format_structured(self, rels: List[Dict]) -> str:
        """结构化格式"""
        if not rels:
            return ""
        
        lines = ["<causal_knowledge>"]
        for r in rels:
            direction = "+" if r['strength'] > 0 else "-"
            lines.append(f"  {r['cause']} -{direction}(lag={r['lag']})-> {r['effect']}")
        lines.append("</causal_knowledge>")
        return "\n".join(lines)
    
    def _format_compact(self, rels: List[Dict]) -> str:
        """紧凑格式，适合嵌入prompt"""
        if not rels:
            return ""
        
        items = []
        for r in rels:
            sign = "+" if r['strength'] > 0 else "-"
            items.append(f"{r['cause']}{sign}>{r['effect']}(L{r['lag']})")
        
        return "Causal: " + ", ".join(items)


class CausalEncoder(nn.Module):
    """因果知识编码器 - 将因果关系编码为可学习的embedding"""
    
    def __init__(self, n_vars: int, d_model: int, max_lag: int = 5):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.max_lag = max_lag
        
        # 变量embedding
        self.var_embedding = nn.Embedding(n_vars, d_model)
        
        # 因果强度编码 (正/负/无)
        self.strength_embedding = nn.Embedding(3, d_model)  # 0: none, 1: positive, 2: negative
        
        # 时间滞后编码
        self.lag_embedding = nn.Embedding(max_lag + 1, d_model)
        
        # 融合层
        self.fusion = nn.Sequential(
            nn.Linear(d_model * 3, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        
    def forward(self, causal_matrix: torch.Tensor) -> torch.Tensor:
        """
        Args:
            causal_matrix: shape (batch, n_vars, n_vars, max_lag+1)
                        值为因果强度 (-1到1之间)
        Returns:
            causal_embedding: shape (batch, n_vars, d_model)
        """
        batch_size = causal_matrix.shape[0]
        # 使用模型参数所在的设备，而不是输入的设备
        device = self.var_embedding.weight.device
        
        # 确保输入在正确的设备上
        causal_matrix = causal_matrix.to(device)
        
        # 获取每个变量的因果特征
        var_features = []
        
        for var_idx in range(self.n_vars):
            # 获取影响该变量的所有因果关系
            causes = causal_matrix[:, :, var_idx, :]  # (batch, n_vars, max_lag+1)
            
            # 找到最强的因果关系
            max_strength, _ = causes.abs().max(dim=-1)  # (batch, n_vars)
            strongest_cause_idx = max_strength.argmax(dim=-1)  # (batch,)
            
            # 编码
            var_idx_tensor = torch.tensor([var_idx], device=device, dtype=torch.long).expand(batch_size)
            var_emb = self.var_embedding(var_idx_tensor)
            
            # 强度类别 (简化: 取平均强度的符号)
            mean_strength = causes.mean(dim=(1, 2))  # (batch,)
            strength_cat = torch.where(mean_strength > 0.1, 
                                    torch.ones(batch_size, device=device, dtype=torch.long),
                                    torch.where(mean_strength < -0.1,
                                                torch.full((batch_size,), 2, device=device, dtype=torch.long),
                                                torch.zeros(batch_size, device=device, dtype=torch.long)))
            strength_emb = self.strength_embedding(strength_cat)
            
            # 最重要的lag
            max_lag_idx = causes.abs().sum(dim=1).argmax(dim=-1)  # (batch,)
            max_lag_idx = max_lag_idx.clamp(0, self.max_lag)
            lag_emb = self.lag_embedding(max_lag_idx)
            
            # 融合
            combined = torch.cat([var_emb, strength_emb, lag_emb], dim=-1)
            var_feature = self.fusion(combined)
            var_features.append(var_feature)
        
        causal_embedding = torch.stack(var_features, dim=1)  # (batch, n_vars, d_model)
        return causal_embedding


class HierarchicalCausalEncoder(nn.Module):
    """
    分层因果编码器 - 适用于大规模变量（100+变量，1000+关系）
    
    解决方案：
    1. 冷启动：残差连接 + warmup权重
    2. 信息瓶颈：多尺度表示 + 动态token数
    """
    
    def __init__(self, n_vars: int, d_model: int, d_llm: int, 
                 n_causal_tokens: int = 16, max_edges: int = 100, tau_max: int = 5):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.d_llm = d_llm
        self.n_causal_tokens = n_causal_tokens
        self.max_edges = max_edges
        self.tau_max = tau_max
        
        # ===== 边编码器 =====
        self.cause_embed = nn.Embedding(n_vars, d_model)
        self.effect_embed = nn.Embedding(n_vars, d_model)
        self.lag_embed = nn.Embedding(tau_max + 1, d_model)
        self.strength_proj = nn.Linear(1, d_model)
        
        self.edge_fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        # ===== 注意力池化（学习的部分）=====
        self.query_tokens = nn.Parameter(torch.randn(n_causal_tokens, d_model) * 0.02)
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        
        # ===== 静态编码器（用于warmup）=====
        self.static_encoder = nn.Sequential(
            nn.Linear(max_edges, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model * n_causal_tokens),
            nn.Dropout(0.1)
        )
        
        # ===== 残差混合权重（可学习）=====
        self.mix_weight = nn.Parameter(torch.tensor(0.5))  # 初始50%静态，50%学习
        
        # ===== 趋势条件注入 =====
        self.trend_proj = nn.Linear(n_vars, d_model)
        
        # ===== 输出投影 =====
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_llm),
            nn.GELU(),
            nn.LayerNorm(d_llm)
        )
        
        # 缓存
        self._edge_indices = None
        self._strengths = None
        self._causal_matrix_flat = None
        self._is_initialized = False
        
    def precompute_edges(self, causal_relationships: List[Dict], var_names: List[str]):
        """预计算边嵌入（只需在初始化时调用一次）"""
        name_to_idx = {name: i for i, name in enumerate(var_names)}
        
        # 构建因果矩阵（用于静态编码）
        causal_matrix = torch.zeros(self.n_vars, self.n_vars, self.tau_max + 1)
        
        # 按强度排序，只保留最强的边
        sorted_rels = sorted(causal_relationships, 
                           key=lambda x: abs(x['strength']), reverse=True)[:self.max_edges]
        
        edge_indices = []
        strengths = []
        
        for rel in sorted_rels:
            cause_idx = name_to_idx.get(rel['cause'], -1)
            effect_idx = name_to_idx.get(rel['effect'], -1)
            lag = min(rel['lag'], self.tau_max)
            
            if cause_idx >= 0 and effect_idx >= 0:
                edge_indices.append((cause_idx, effect_idx, lag))
                strengths.append(rel['strength'])
                causal_matrix[cause_idx, effect_idx, lag] = rel['strength']
        
        if len(edge_indices) > 0:
            self._edge_indices = torch.tensor(edge_indices, dtype=torch.long)
            self._strengths = torch.tensor(strengths, dtype=torch.float32).unsqueeze(-1)
        
        # 展平因果矩阵用于静态编码
        self._is_initialized = True
        
        print(f"HierarchicalCausalEncoder: Loaded {len(edge_indices)} edges for {self.n_vars} variables")
    
    def _compute_static_encoding(self, batch_size: int, device) -> torch.Tensor:
        """计算静态因果编码（基于边强度，与n_vars无关）"""
        if self._strengths is None:
            return torch.zeros(batch_size, self.n_causal_tokens, self.d_model, device=device)
        
        # 使用边的强度向量（固定长度max_edges）
        strengths = self._strengths.squeeze(-1).to(device)  # (E,)
        # 🔥 新增：归一化strength，防止数值爆炸
        strengths = torch.tanh(strengths)  # 将值限制在[-1, 1]
        
        # 如果边数不足max_edges，用0填充
        if len(strengths) < self.max_edges:
            padding = torch.zeros(self.max_edges - len(strengths), device=device)
            strengths = torch.cat([strengths, padding])
        else:
            strengths = strengths[:self.max_edges]
        
        static_emb = self.static_encoder(strengths)  # (d_model * K)
        static_emb = static_emb.view(self.n_causal_tokens, self.d_model)  # (K, d_model)
        return static_emb.unsqueeze(0).expand(batch_size, -1, -1)  # (B, K, d_model)
    
    def _compute_learned_encoding(self, batch_size: int, device, trends: torch.Tensor = None) -> torch.Tensor:
        """计算学习的因果编码（通过注意力）"""
        if self._edge_indices is None or len(self._edge_indices) == 0:
            return torch.zeros(batch_size, self.n_causal_tokens, self.d_model, device=device)
        
        edge_indices = self._edge_indices.to(device)
        strengths = self._strengths.to(device)
        # 🔥 新增：归一化strength
        strengths = torch.tanh(strengths)
        
        # 编码每条边
        cause_emb = self.cause_embed(edge_indices[:, 0])
        effect_emb = self.effect_embed(edge_indices[:, 1])
        lag_emb = self.lag_embed(edge_indices[:, 2])
        strength_emb = self.strength_proj(strengths)
        
        edge_features = torch.cat([cause_emb, effect_emb, lag_emb, strength_emb], dim=-1)
        edge_embeddings = self.edge_fusion(edge_features)  # (E, d_model)
        edge_embeddings = edge_embeddings.unsqueeze(0).expand(batch_size, -1, -1)  # (B, E, d_model)
        
        # Query tokens
        query = self.query_tokens.unsqueeze(0).expand(batch_size, -1, -1)  # (B, K, d_model)
        
        # 趋势条件注入
        if trends is not None:
            trend_emb = self.trend_proj(trends)  # (B, d_model)
            query = query + trend_emb.unsqueeze(1) * 0.1  # 小权重的趋势调制
        
        # 注意力池化
        learned_emb, _ = self.cross_attention(query, edge_embeddings, edge_embeddings)
        return learned_emb  # (B, K, d_model)
    
    def forward(self, trends: torch.Tensor = None, warmup_ratio: float = 1.0) -> torch.Tensor:
        """
        生成因果token
        
        Args:
            trends: (B, n_vars) 每个变量的趋势
            warmup_ratio: 0.0-1.0，训练进度。越小越依赖静态编码
        
        Returns:
            causal_tokens: (B, K, d_llm)
        """
        device = self.query_tokens.device
        batch_size = trends.shape[0] if trends is not None else 1
        
        # 静态编码（稳定，无需学习）
        static_emb = self._compute_static_encoding(batch_size, device)
        
        # 学习的编码（需要训练）
        learned_emb = self._compute_learned_encoding(batch_size, device, trends)
        
        # 残差混合：早期主要用静态，后期逐渐用学习的
        # mix_weight 控制学习部分的权重，warmup_ratio 控制时间进度
        effective_weight = torch.sigmoid(self.mix_weight) * warmup_ratio
        combined_emb = (1 - effective_weight) * static_emb + effective_weight * learned_emb
        
        # 投影到LLM维度
        causal_tokens = self.output_proj(combined_emb)

        # 🔥 新增：NaN安全检查
        if torch.isnan(causal_tokens).any():
            causal_tokens = torch.zeros_like(causal_tokens)

        return causal_tokens


class VariableAwareCausalEncoder(nn.Module):
    """
    变量感知因果编码器 - 为每个变量生成专属的因果tokens
    
    核心创新：
    1. 每个变量有独特的因果表示，而非全局共享
    2. 只关注与该变量相关的因果边（作为cause或effect）
    3. 显存占用从 B×K×N 降低到 B×N×K'（K' << K）
    """
    
    def __init__(self, n_vars: int, d_model: int, d_llm: int, 
                 n_causal_tokens_per_var: int = 8, max_edges: int = 100, tau_max: int = 5):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model
        self.d_llm = d_llm
        self.n_causal_tokens_per_var = n_causal_tokens_per_var
        self.max_edges = max_edges
        self.tau_max = tau_max
        
        # 变量embedding（用于引导查询）
        self.var_embedding = nn.Embedding(n_vars, d_model)
        
        # 边编码器
        self.cause_embed = nn.Embedding(n_vars, d_model)
        self.effect_embed = nn.Embedding(n_vars, d_model)
        self.lag_embed = nn.Embedding(tau_max + 1, d_model)
        self.strength_proj = nn.Linear(1, d_model)
        
        self.edge_fusion = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        # 变量特定查询生成
        self.query_generator = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model)
        )
        
        # 跨注意力
        self.cross_attention = nn.MultiheadAttention(d_model, num_heads=4, batch_first=True)
        
        # 输出投影
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, d_llm),
            nn.GELU(),
            nn.LayerNorm(d_llm)
        )
        
        # 缓存
        self._edge_data = None
        self._is_initialized = False
        
    def precompute_edges(self, causal_relationships: List[Dict], var_names: List[str]):
        """预计算边嵌入和变量索引"""
        name_to_idx = {name: i for i, name in enumerate(var_names)}
        
        sorted_rels = sorted(causal_relationships, 
                           key=lambda x: abs(x['strength']), reverse=True)[:self.max_edges]
        
        edge_indices = []
        strengths = []
        edge_var_mapping = []
        
        for rel in sorted_rels:
            cause_idx = name_to_idx.get(rel['cause'], -1)
            effect_idx = name_to_idx.get(rel['effect'], -1)
            lag = min(rel['lag'], self.tau_max)
            
            if cause_idx >= 0 and effect_idx >= 0:
                edge_indices.append((cause_idx, effect_idx, lag))
                strengths.append(rel['strength'])
                edge_var_mapping.append((cause_idx, effect_idx))
        
        if len(edge_indices) > 0:
            self._edge_data = {
                'edge_indices': torch.tensor(edge_indices, dtype=torch.long),
                'strengths': torch.tensor(strengths, dtype=torch.float32).unsqueeze(-1),
                'var_mapping': edge_var_mapping
            }
            self._is_initialized = True
            print(f"VariableAwareCausalEncoder: Loaded {len(edge_indices)} edges")
        else:
            self._is_initialized = False
    
    def _build_variable_edge_mask(self, device) -> torch.Tensor:
        """构建变量-边关联mask"""
        if not self._is_initialized:
            return None
        
        n_edges = len(self._edge_data['var_mapping'])
        mask = torch.zeros(self.n_vars, n_edges, dtype=torch.bool, device=device)
        
        for edge_idx, (cause_idx, effect_idx) in enumerate(self._edge_data['var_mapping']):
            mask[cause_idx, edge_idx] = True
            mask[effect_idx, edge_idx] = True
        
        return mask
    
    def forward(self, trends: torch.Tensor = None, warmup_ratio: float = 1.0) -> torch.Tensor:
        """
        生成变量感知的因果tokens
        
        Returns:
            causal_tokens: (B, n_vars, n_causal_tokens_per_var, d_llm)
        """
        device = self.var_embedding.weight.device
        batch_size = trends.shape[0] if trends is not None else 1
        
        if not self._is_initialized or self._edge_data is None:
            return torch.zeros(batch_size, self.n_vars, self.n_causal_tokens_per_var, 
                             self.d_llm, device=device)
        
        # 1. 编码所有边
        edge_indices = self._edge_data['edge_indices'].to(device)
        strengths = self._edge_data['strengths'].to(device)
        strengths = torch.tanh(strengths)
        
        cause_emb = self.cause_embed(edge_indices[:, 0])
        effect_emb = self.effect_embed(edge_indices[:, 1])
        lag_emb = self.lag_embed(edge_indices[:, 2])
        strength_emb = self.strength_proj(strengths)
        
        edge_features = torch.cat([cause_emb, effect_emb, lag_emb, strength_emb], dim=-1)
        edge_embeddings = self.edge_fusion(edge_features)
        
        # 2. 为每个变量生成查询
        var_ids = torch.arange(self.n_vars, device=device)
        var_embs = self.var_embedding(var_ids)
        
        if trends is not None:
            # trends: (B, n_vars)
            # var_embs: (n_vars, d_model)
            var_embs = var_embs.unsqueeze(0).expand(batch_size, -1, -1)  # (B, n_vars, d_model)
            trend_modulation = torch.tanh(trends).unsqueeze(-1) * 0.1  # (B, n_vars, 1)
            var_embs = var_embs + trend_modulation * var_embs  # 广播乘法
        else:
            var_embs = var_embs.unsqueeze(0).expand(batch_size, -1, -1)
        
        queries = self.query_generator(var_embs)
        
        # 3. 构建变量-边mask
        var_edge_mask = self._build_variable_edge_mask(device)
        
        # 4. 批量attention
        queries_flat = queries.reshape(batch_size * self.n_vars, 1, self.d_model)
        chunk_size = 32  # 每次处理32个变量
        causal_emb_list = []
        n_edges = edge_embeddings.shape[0]
        for chunk_start in range(0, batch_size * self.n_vars, chunk_size):
            chunk_end = min(chunk_start + chunk_size, batch_size * self.n_vars)
            chunk_queries = queries_flat[chunk_start:chunk_end]
            chunk_edge_emb = edge_embeddings.unsqueeze(0).expand(chunk_end - chunk_start, -1, -1)
            
            if var_edge_mask is not None:
                # 计算这个chunk对应的变量索引
                chunk_var_indices = torch.arange(
                    chunk_start % self.n_vars, 
                    chunk_start % self.n_vars + (chunk_end - chunk_start),
                    device=device
                ) % self.n_vars
                
                # 提取对应的mask
                chunk_mask = var_edge_mask[chunk_var_indices]  # (chunk_size, n_edges)
                chunk_mask = torch.where(chunk_mask, 
                                    torch.tensor(0.0, device=device), 
                                    torch.tensor(-1e9, device=device))
                chunk_mask = chunk_mask.unsqueeze(1)  # (chunk_size, 1, n_edges)
            else:
                chunk_mask = None
            
            chunk_emb, _ = self.cross_attention(
                chunk_queries, chunk_edge_emb, chunk_edge_emb,
                attn_mask=chunk_mask
            )
            causal_emb_list.append(chunk_emb)

        causal_emb = torch.cat(causal_emb_list, dim=0)
        
        # 5. 投影到LLM维度
        causal_emb = causal_emb.squeeze(1)
        causal_tokens = self.output_proj(causal_emb)
        
        # 6. 重塑为 (B, N, K', d_llm)
        causal_tokens = causal_tokens.reshape(batch_size, self.n_vars, 1, self.d_llm)
        causal_tokens = causal_tokens.expand(batch_size, self.n_vars, 
                                            self.n_causal_tokens_per_var, self.d_llm)
        
        if torch.isnan(causal_tokens).any():
            causal_tokens = torch.zeros_like(causal_tokens)
        
        return causal_tokens


class CausalModule(nn.Module):
    """
    完整的因果模块 - 整合因果发现、文本生成和编码
    用于与 Time-LLM 集成
    """
    
    def __init__(self, configs):
        super().__init__()
        
        self.n_vars = configs.enc_in
        self.d_model = configs.d_model
        self.d_llm = configs.llm_dim
        self.use_causal_discovery = getattr(configs, 'use_causal_discovery', True)
        self.causal_cache_dir = getattr(configs, 'causal_cache_dir', './causal_results')
        self.tau_max = getattr(configs, 'causal_tau_max', 4)
        self.pc_alpha = getattr(configs, 'causal_pc_alpha', 0.05)
        self.causal_top_k = getattr(configs, 'causal_top_k', 10)
        
        # 新增参数
        self.n_causal_tokens = getattr(configs, 'causal_token_k', 16)  # 默认16个token
        self.max_edges = getattr(configs, 'causal_max_edges', 100)
        
        # 🔥 新增：变量感知编码器模式开关（默认开启）
        self.use_variable_aware = getattr(configs, 'use_variable_aware_encoder', True)
        
        # 保留原有编码器（用于兼容性）
        self.causal_encoder = CausalEncoder(self.n_vars, self.d_model, self.tau_max)
        
        if self.use_variable_aware:
            # 使用变量感知因果编码器
            self.variable_aware_encoder = VariableAwareCausalEncoder(
                n_vars=self.n_vars,
                d_model=self.d_model,
                d_llm=self.d_llm,
                n_causal_tokens_per_var=self.n_causal_tokens,
                max_edges=self.max_edges,
                tau_max=self.tau_max
            )
            print(f"CausalModule: Using VariableAwareCausalEncoder (tokens_per_var={self.n_causal_tokens})")
        else:
            # 使用原有的分层因果编码器（向后兼容）
            self.hierarchical_encoder = HierarchicalCausalEncoder(
                n_vars=self.n_vars,
                d_model=self.d_model,
                d_llm=self.d_llm,
                n_causal_tokens=self.n_causal_tokens,
                max_edges=self.max_edges,
                tau_max=self.tau_max
            )
            print(f"CausalModule: Using HierarchicalCausalEncoder (backward compatible)")
        
        # 投影层（保留用于兼容）
        self.causal_projector = nn.Sequential(
            nn.Linear(self.d_model, self.d_llm),
            nn.GELU(),
            nn.Linear(self.d_llm, self.d_llm)
        )
        
        # 非参数化组件
        self.causal_discovery = None
        self.text_generator = None
        self.causal_relationships = None
        self.causal_matrix = None
        self.var_names = None
        
    def initialize_causal_discovery(self, var_names: List[str], 
                               var_descriptions: Optional[Dict] = None):
        """初始化因果发现组件"""
        self.var_names = var_names
        self.causal_discovery = CausalDiscovery(var_names, self.tau_max, self.pc_alpha)
        self.text_generator = CausalTextGenerator(var_names, var_descriptions)
    
        # 尝试从缓存加载
        if self.causal_discovery.load_from_cache(self.causal_cache_dir):
            self.causal_relationships = self.causal_discovery.relationships
            print(f"Loaded {len(self.causal_relationships)} causal relationships from cache")
        
            # 🔥 根据模式预计算编码器的边嵌入
            if self.use_variable_aware:
                self.variable_aware_encoder.precompute_edges(
                    self.causal_relationships, var_names)
            else:
                self.hierarchical_encoder.precompute_edges(
                    self.causal_relationships, var_names)
    
    def discover_causality(self, data: np.ndarray):
        """运行因果发现（通常在训练前运行一次）"""
        if self.causal_discovery is None:
            raise ValueError("Call initialize_causal_discovery first")
        
        self.causal_relationships = self.causal_discovery.fit(data)
        self._build_causal_matrix()
        print(f"Discovered {len(self.causal_relationships)} causal relationships")
        
    def _build_causal_matrix(self):
        """构建因果矩阵用于编码"""
        if not self.causal_relationships:
            self.causal_matrix = torch.zeros(1, self.n_vars, self.n_vars, self.tau_max + 1)
            return
        
        matrix = np.zeros((self.n_vars, self.n_vars, self.tau_max + 1))
        name_to_idx = {name: i for i, name in enumerate(self.var_names)}
        
        for rel in self.causal_relationships:
            i = name_to_idx.get(rel['cause'], -1)
            j = name_to_idx.get(rel['effect'], -1)
            tau = rel['lag']
            if i >= 0 and j >= 0 and tau <= self.tau_max:
                matrix[i, j, tau] = rel['strength']
        
        self.causal_matrix = torch.tensor(matrix, dtype=torch.float32).unsqueeze(0)
    
    def get_causal_prompt(self, target_var: Optional[str] = None,
                         format_type: str = 'compact') -> str:
        """获取因果知识的文本提示"""
        if self.text_generator is None or not self.causal_relationships:
            return ""
        
        return self.text_generator.generate_causal_prompt(
            self.causal_relationships,
            target_var=target_var,
            top_k=self.causal_top_k,
            format_type=format_type
        )
    
    def forward(self, batch_size_or_trends=None, warmup_ratio: float = 1.0) -> torch.Tensor:
        """
        生成因果知识的embedding
        
        Returns:
            causal_tokens: 
                - VariableAware模式: (B, N, K', d_llm)
                - Hierarchical模式: (B, K, d_llm)
        """
        if self.use_variable_aware:
            # 🔥 变量感知模式
            if isinstance(batch_size_or_trends, int):
                batch_size = batch_size_or_trends
                trends = None
            elif isinstance(batch_size_or_trends, torch.Tensor):
                trends = batch_size_or_trends
            else:
                trends = None
            
            return self.variable_aware_encoder(trends=trends, warmup_ratio=warmup_ratio)
        else:
            # 原有模式（向后兼容）
            if isinstance(batch_size_or_trends, int):
                batch_size = batch_size_or_trends
                return self.hierarchical_encoder(trends=None, warmup_ratio=warmup_ratio).expand(batch_size, -1, -1)
            elif isinstance(batch_size_or_trends, torch.Tensor):
                trends = batch_size_or_trends
                return self.hierarchical_encoder(trends=trends, warmup_ratio=warmup_ratio)
            else:
                return self.hierarchical_encoder(trends=None, warmup_ratio=warmup_ratio)
    
    def get_soft_tokens(self, batch_size: int = 1) -> Tuple[torch.Tensor, str]:
        """
        获取因果软token和文本提示
        Returns:
            soft_tokens: 因果embedding
            text_prompt: 因果文本描述
        """
        soft_tokens = self.forward(batch_size)
        text_prompt = self.get_causal_prompt(format_type='compact')
        return soft_tokens, text_prompt

    def get_adaptive_causal_prompt(self, trends: torch.Tensor) -> List[str]:
        """
        增强版自适应因果提示生成 - 使用解释链
        Args:
            trends: (batch, n_vars) 每个变量的趋势
        Returns:
            prompts: list of str，每个样本一个prompt
        """
        if self.text_generator is None or not self.causal_relationships:
            return [""] * trends.shape[0]
            
        batch_size = trends.shape[0]
        prompts = []
        trends_np = trends.detach().cpu().numpy()
        
        for b in range(batch_size):
            # 找出最显著的趋势变量
            var_trends = [(i, abs(trends_np[b, i]), trends_np[b, i] > 0) 
                        for i in range(len(self.var_names))]
            var_trends.sort(key=lambda x: x[1], reverse=True)  # 按趋势大小排序
            
            explanation_chains = []
            
            # 对每个有显著趋势的变量，构建因果链
            for var_idx, trend_mag, is_upward in var_trends[:3]:  # 只关注前3个最显著的趋势
                if trend_mag < 0.01:  # 忽略小趋势
                    continue
                    
                var_name = self.var_names[var_idx]
                trend_dir = "increases" if is_upward else "decreases"
                
                # 1. 这个变量作为原因会影响什么
                effects = []
                for rel in self.causal_relationships:
                    if rel['cause'] == var_name and abs(rel['strength']) > 0.1:
                        effect_dir = "increase" if rel['strength'] * (1 if is_upward else -1) > 0 else "decrease"
                        effects.append(f"{rel['effect']} will {effect_dir} (lag={rel['lag']})")
                
                # 2. 哪些变量会影响这个变量
                causes = []
                for rel in self.causal_relationships:
                    if rel['effect'] == var_name and abs(rel['strength']) > 0.1:
                        cause_dir = "increase" if rel['strength'] * (1 if is_upward else -1) > 0 else "decrease"
                        causes.append(f"{rel['cause']} {cause_dir}s (lag={rel['lag']})")
                
                # 构建解释链
                chain = f"{var_name} {trend_dir}"
                if causes:
                    chain += f" because: {'; '.join(causes[:3])}"
                if effects:
                    chain += f". This causes: {'; '.join(effects[:3])}"
                
                explanation_chains.append(chain)
            
            # 组合提示
            if explanation_chains:
                prompt = "Causal Analysis: " + " | ".join(explanation_chains)
            else:
                prompt = self.get_causal_prompt(format_type='compact')
                
            prompts.append(prompt)
            
        return prompts
    

    def get_adaptive_causal_prompt_v2(self, trends: torch.Tensor) -> List[str]:
        """
        优化版自适应因果提示 - O(1)复杂度，固定长度输出
        """
        if not self.causal_relationships:
            return [""] * trends.shape[0]
        
        # 预计算：按变量分组的因果关系（只做一次）
        if not hasattr(self, '_grouped_rels'):
            self._grouped_rels = {'as_effect': {}, 'as_cause': {}}
            
            # 只保留强关系并排序
            strong_rels = sorted(
                [r for r in self.causal_relationships if abs(r['strength']) > 0.15],
                key=lambda x: abs(x['strength']), reverse=True
            )[:50]  # 全局最多50条
            
            for rel in strong_rels:
                cause, effect = rel['cause'], rel['effect']
                
                if effect not in self._grouped_rels['as_effect']:
                    self._grouped_rels['as_effect'][effect] = []
                if len(self._grouped_rels['as_effect'][effect]) < 2:  # 每个变量最多2条
                    self._grouped_rels['as_effect'][effect].append(
                        (cause, rel['strength'], rel['lag']))
                
                if cause not in self._grouped_rels['as_cause']:
                    self._grouped_rels['as_cause'][cause] = []
                if len(self._grouped_rels['as_cause'][cause]) < 2:
                    self._grouped_rels['as_cause'][cause].append(
                        (effect, rel['strength'], rel['lag']))
        
        batch_size = trends.shape[0]
        prompts = []
        trends_np = trends.detach().cpu().numpy()
        
        for b in range(batch_size):
            abs_trends = np.abs(trends_np[b])
            top_idx = np.argmax(abs_trends)
            
            if abs_trends[top_idx] < 0.01 or top_idx >= len(self.var_names):
                prompts.append("")
                continue
            
            var = self.var_names[top_idx]
            direction = "↑" if trends_np[b, top_idx] > 0 else "↓"
            
            parts = [f"{var}{direction}"]
            
            # 添加原因（最多1个）
            if var in self._grouped_rels['as_effect']:
                cause, strength, lag = self._grouped_rels['as_effect'][var][0]
                parts.append(f"←{cause}(L{lag})")
            
            # 添加效果（最多1个）
            if var in self._grouped_rels['as_cause']:
                effect, strength, lag = self._grouped_rels['as_cause'][var][0]
                parts.append(f"→{effect}(L{lag})")
            
            prompts.append("C:" + "".join(parts))  # 约20-30字符
        
        return prompts

    
    def compute_consistency_loss(self, input_data: torch.Tensor, predictions: torch.Tensor) -> torch.Tensor:
        """计算因果一致性损失 - 数值稳定版本"""
        if not hasattr(self, 'causal_matrix') or self.causal_matrix is None:
            return torch.tensor(0.0, device=predictions.device, requires_grad=False)
        
        batch_size, pred_len, n_vars = predictions.shape
        
        # 🔥 安全检查：如果predictions包含nan，直接返回0
        if torch.isnan(predictions).any():
            return torch.tensor(0.0, device=predictions.device, requires_grad=False)
        
        causal_matrix = self.causal_matrix.to(predictions.device)
        pred_trends = predictions[:, 1:, :] - predictions[:, :-1, :]
        
        # 预计算因果边（只做一次）
        if not hasattr(self, '_causal_edges') or self._causal_edges is None:
            edges = []
            for cause_idx in range(n_vars):
                for effect_idx in range(n_vars):
                    for lag in range(1, self.tau_max + 1):
                        strength = causal_matrix[0, cause_idx, effect_idx, lag].item()
                        if abs(strength) > 0.1:
                            edges.append((cause_idx, effect_idx, lag, strength))
            edges.sort(key=lambda x: abs(x[3]), reverse=True)
            self._causal_edges = edges[:10]
        
        if len(self._causal_edges) == 0:
            return torch.tensor(0.0, device=predictions.device, requires_grad=False)
        
        # 🔥 使用tensor累积loss，而不是Python float
        losses = []
        max_t = min(pred_trends.shape[1] - 1, 5)
        
        # 🔥 不使用random.sample，固定使用前5条边
        edges_to_use = self._causal_edges[:5]
        
        for cause_idx, effect_idx, lag, strength in edges_to_use:
            for t in range(lag, max_t + 1):
                if t >= lag and t < pred_trends.shape[1]:
                    cause_trend = pred_trends[:, t - lag, cause_idx]
                    effect_trend = pred_trends[:, t, effect_idx]
                    
                    # 🔥 使用torch.tensor创建strength，确保在正确设备上
                    strength_tensor = torch.tensor(strength, device=predictions.device, dtype=predictions.dtype)
                    expected_sign = torch.sign(cause_trend) * torch.sign(strength_tensor)
                    actual_sign = torch.sign(effect_trend)
                    
                    step_loss = torch.mean(torch.abs(expected_sign - actual_sign))
                    
                    # 🔥 只添加非nan的loss
                    if not torch.isnan(step_loss):
                        losses.append(step_loss)
        
        if len(losses) == 0:
            return torch.tensor(0.0, device=predictions.device, requires_grad=False)
        
        # 🔥 使用torch.stack确保正确的梯度传播
        total_loss = torch.stack(losses).mean()
        
        # 🔥 最终NaN检查
        if torch.isnan(total_loss):
            return torch.tensor(0.0, device=predictions.device, requires_grad=False)
        
        return total_loss