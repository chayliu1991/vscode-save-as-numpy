from transformers import BartForConditionalGeneration, BartTokenizer
import torch
from torch import nn

model_path = "./bart_model/facebook/bart-large-cnn/"
model = BartForConditionalGeneration.from_pretrained(model_path)
tokenizer = BartTokenizer.from_pretrained(model_path)
model.eval()


class EncoderWrapper(nn.Module):
    def __init__(self, model):
        super(EncoderWrapper, self).__init__()
        self.encoder = model.get_encoder()
        self.decoder_layers = model.get_decoder().layers

    def forward(self, input_ids, attention_mask):
        outputs = self.encoder(
            input_ids=input_ids, attention_mask=attention_mask)

        last_hidden_state = outputs.last_hidden_state
        stacked_cross_k = []
        stacked_cross_v = []
        for i, layer in enumerate(self.decoder_layers):
            cross_attention_module = self.decoder_layers[i].encoder_attn
            k_proj_weight = cross_attention_module.k_proj.weight
            v_proj_weight = cross_attention_module.v_proj.weight
            cross_k = torch.matmul(
                last_hidden_state, k_proj_weight.transpose(0, 1))
            cross_v = torch.matmul(
                last_hidden_state, v_proj_weight.transpose(0, 1))
            num_heads = cross_attention_module.num_heads
            head_dim = cross_attention_module.head_dim

            cross_k = cross_k.view(
                last_hidden_state.shape[0], -1, num_heads, head_dim
            ).transpose(1, 2)

            cross_v = cross_v.view(
                last_hidden_state.shape[0], -1, num_heads, head_dim
            ).transpose(1, 2)

            stacked_cross_k.append(cross_k)
            stacked_cross_v.append(cross_v)
            cross_k_stacked = torch.stack(stacked_cross_k, dim=0)
            cross_v_stacked = torch.stack(stacked_cross_v, dim=0)
        return cross_k_stacked, cross_v_stacked


class DecoderWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.decoder = model.get_decoder()
        self.lm_head = model.lm_head
        self.num_decoder_layers = len(self.decoder.layers)
        self.num_heads = self.decoder.config.num_attention_heads
        self.head_dim = self.decoder.config.d_model // self.num_heads

    def forward(self, input_ids, cross_k_stacked, cross_v_stacked, self_k_stacked, self_v_stacked, step_idx):
        # 构建适合模型输入的 past_key_values 元组列表
        past_key_values = []
        for i in range(self.num_decoder_layers):
            cross_k = cross_k_stacked[i:i+1]
            cross_v = cross_v_stacked[i:i+1]

            # 从静态缓存中取出之前计算好的 self-kv
            self_k = self_k_stacked[i:i+1, :, :step_idx, :]
            self_v = self_v_stacked[i:i+1, :, :step_idx, :]

            past_key_values.append((self_k, self_v, cross_k, cross_v))

        # 调用 BART 解码器，进行单步计算，不再需要传入 encoder_hidden_states
        decoder_outputs = self.decoder(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True
        )

        # 获取 logits
        logits = self.lm_head(decoder_outputs.last_hidden_state)

        # 获取新计算的 self-kv
        new_self_kvs = decoder_outputs.past_key_values

        # 将新计算的 self-kv 写入预分配的静态张量
        for i in range(self.num_decoder_layers):
            new_self_k = new_self_kvs[i][0]
            new_self_v = new_self_kvs[i][1]
            self_k_stacked[i:i+1, :, step_idx:step_idx +
                           1, :] = new_self_k[:, :, -1:, :]
            self_v_stacked[i:i+1, :, step_idx:step_idx +
                           1, :] = new_self_v[:, :, -1:, :]

        return logits, self_k_stacked, self_v_stacked


BATCH_SIZE = 1
MAX_ENCODER_LENGTH = 1024
DUMMY_ENCODER_INPUTS = {
    "input_ids": torch.zeros(BATCH_SIZE, MAX_ENCODER_LENGTH, dtype=torch.long),
    "attention_mask": torch.ones(BATCH_SIZE, MAX_ENCODER_LENGTH, dtype=torch.long)
}
encoder_onnx_path = "bart_encoder_static.onnx"
encoder_wrapper = EncoderWrapper(model)

# Export the encoder model
torch.onnx.export(
    encoder_wrapper,
    (DUMMY_ENCODER_INPUTS["input_ids"],
     DUMMY_ENCODER_INPUTS["attention_mask"]),
    encoder_onnx_path,
    input_names=["input_ids", "attention_mask"],
    output_names=["cross_k_stacked", "cross_v_stacked"],
    dynamic_axes=None,  # Crucially, set dynamic_axes to None for static shapes
    opset_version=17,
)

print(f"Static Encoder ONNX model exported to {encoder_onnx_path}")


BATCH_SIZE = 1
MAX_DECODER_LENGTH = 142
NUM_LAYERS = model.config.decoder_layers
NUM_HEADS = model.config.num_attention_heads
HEAD_DIM = model.config.d_model // NUM_HEADS

DUMMY_DECODER_INPUTS = {
    "input_ids": torch.zeros(BATCH_SIZE, 1, dtype=torch.long),
    "cross_k_stacked": torch.zeros(
        NUM_LAYERS, BATCH_SIZE, NUM_HEADS, MAX_ENCODER_LENGTH, HEAD_DIM
    ),
    "cross_v_stacked": torch.zeros(
        NUM_LAYERS, BATCH_SIZE, NUM_HEADS, MAX_ENCODER_LENGTH, HEAD_DIM
    ),
    # self_k and self_v are for the first step (step_idx=0), so their sequence length is 0
    "self_k_stacked": torch.zeros(
        NUM_LAYERS, BATCH_SIZE, NUM_HEADS, MAX_DECODER_LENGTH, HEAD_DIM
    ),
    "self_v_stacked": torch.zeros(
        NUM_LAYERS, BATCH_SIZE, NUM_HEADS, MAX_DECODER_LENGTH, HEAD_DIM
    ),
    "step_idx": torch.tensor(0)
}

decoder_onnx_path = "bart_decoder_static.onnx"
decoder_wrapper = DecoderWrapper(model)
torch.onnx.export(
    decoder_wrapper,
    (
        DUMMY_DECODER_INPUTS["input_ids"],
        DUMMY_DECODER_INPUTS["cross_k_stacked"],
        DUMMY_DECODER_INPUTS["cross_v_stacked"],
        DUMMY_DECODER_INPUTS["self_k_stacked"],
        DUMMY_DECODER_INPUTS["self_v_stacked"],
        DUMMY_DECODER_INPUTS["step_idx"]
    ),
    decoder_onnx_path,
    input_names=[
        "input_ids", "cross_k_stacked", "cross_v_stacked",
        "self_k_stacked", "self_v_stacked", "step_idx"
    ],
    output_names=["logits", "self_k_stacked_out", "self_v_stacked_out"],
    dynamic_axes=None,  # Again, set dynamic_axes to None
    opset_version=14,
)

print(f"Static Decoder ONNX model exported to {decoder_onnx_path}")
