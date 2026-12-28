"""
Carregamento do modelo e inferencia.

O modelo e carregado uma unica vez, na inicializacao do servidor, e fica
residente na memoria. Por isso o servidor roda com um unico worker: cada
worker carregaria sua propria copia de 1,1 GB.
"""
import time

import torch
from PIL import Image
from transformers import AutoProcessor, AutoTokenizer, GotOcr2ForConditionalGeneration

import canonizar as C
import config
import template


class Motor:
    def __init__(self, caminho, dispositivo="auto"):
        self.caminho = str(caminho)
        self.dispositivo, self.dtype = self._escolher(dispositivo)

        self.tokenizer = AutoTokenizer.from_pretrained(self.caminho)
        self.processor = AutoProcessor.from_pretrained(self.caminho)

        # Falha cedo e com diagnostico se o template divergir do treinamento.
        self.n_tokens_prompt = template.conferir_template(self.tokenizer)

        self.modelo = GotOcr2ForConditionalGeneration.from_pretrained(
            self.caminho, dtype=self.dtype
        ).to(self.dispositivo).eval()

        self._ids_prompt = self.tokenizer(
            template.montar_prompt(), add_special_tokens=False
        )["input_ids"]

        # 151643 e o eos do modelo; 151645 e o <|im_end|> que fecha a resposta.
        self._parada = [151643, 151645]

    @staticmethod
    def _escolher(pedido):
        if pedido == "cpu" or (pedido == "auto" and not torch.cuda.is_available()):
            return "cpu", torch.float32
        if not torch.cuda.is_available():
            raise RuntimeError("Dispositivo 'cuda' pedido mas nenhuma GPU disponivel.")

        # bfloat16 so e nativo a partir de Ampere (capacidade 8.0). Em Turing,
        # que inclui GTX 16xx e RTX 20xx, ele e emulado e fica lento, mesmo
        # que torch.cuda.is_bf16_supported() retorne verdadeiro. float16 tem
        # suporte em tensor cores desde Turing.
        maior, _ = torch.cuda.get_device_capability()
        if maior >= 8:
            return "cuda", torch.bfloat16
        return "cuda", torch.float16

    def _pixels(self, imagem: Image.Image):
        lote = self.processor.image_processor(images=imagem, return_tensors="pt")
        return lote["pixel_values"].to(self.dispositivo, dtype=self.dtype)

    @torch.inference_mode()
    def reconhecer(self, imagem: Image.Image, max_novos=None):
        t0 = time.perf_counter()
        imagem = imagem.convert("RGB")
        teto = max_novos or config.MAX_NEW_TOKENS

        ids = torch.tensor([self._ids_prompt], device=self.dispositivo)
        atencao = torch.ones_like(ids)

        saida = self.modelo.generate(
            input_ids=ids,
            attention_mask=atencao,
            pixel_values=self._pixels(imagem),
            max_new_tokens=teto,
            do_sample=False,
            num_beams=1,
            eos_token_id=self._parada,
            pad_token_id=151643,
        )

        gerados = saida[0][ids.shape[1]:].tolist()
        texto = self.tokenizer.decode(gerados, skip_special_tokens=True).strip()
        ms = (time.perf_counter() - t0) * 1000

        return {
            "latex": texto,
            "latex_canonico": C.canonizar(texto),
            "tokens_gerados": len(gerados),
            "suspeita_colapso": self._suspeitar(gerados, teto),
            "tempo_ms": round(ms, 1),
            "modelo": config.MODELO,
        }

    @staticmethod
    def _suspeitar(gerados, teto):
        """Heuristica de colapso de geracao.

        Dois sinais: bater no teto de tokens, ou gerar uma sequencia longa com
        diversidade muito baixa, que e a assinatura de laco de repeticao.
        No conjunto de teste do TCC isso ocorreu em 1,75% das amostras.
        """
        if not gerados:
            return True
        if len(gerados) >= teto:
            return True
        if len(gerados) > 40 and len(set(gerados)) / len(gerados) < 0.15:
            return True
        return False