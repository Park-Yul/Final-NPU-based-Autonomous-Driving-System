/* 모델 읽기와 층 실행. 파일 입출력이 없어서 보드(ARM)에서도 그대로 쓸 수 있다. */
#include <string.h>
#include "nn.h"

const char *nn_todo = 0;

/* model.bin = 머리 16바이트 + 층 목록 + bias + m0 + shift + 가중치 */
int nn_load(model_t *m, const void *buf, uint32_t size)
{
    const uint8_t *p = (const uint8_t *)buf;
    uint32_t h[4];                    /* 표시, 층 수, 출력채널 합계, 가중치 바이트 */
    if (size < sizeof h) return -1;
    memcpy(h, p, sizeof h);
    if (h[0] != 0x314D444Eu) return -1;                              /* "NDM1" */
    if (size != sizeof h + h[1] * sizeof(layer_t) + h[2] * 7u + h[3]) return -2;

    p += sizeof h;
    m->n_layers = (int32_t)h[1];
    m->layers = (const layer_t *)p;   p += h[1] * sizeof(layer_t);
    m->bias   = (const int32_t *)p;   p += h[2] * 4u;
    m->m0     = (const uint16_t *)p;  p += h[2] * 2u;
    m->shift  = p;                    p += h[2];
    m->weight = (const int8_t *)p;
    return 0;
}

/* 앞 층의 출력에서 필요한 채널부터 가리키는 주소를 만든다 */
static const int8_t *input_of(const model_t *m, int src, int ch,
                              const int8_t *image, int8_t *const *outs)
{
    if (src < 0) return image;
    const layer_t *s = &m->layers[src];
    return outs[src] + (int32_t)ch * s->out_h * s->out_w;
}

/* CSV의 i번째 줄을 실행한다. 결과는 outs[i]에 들어간다. */
void nn_run_layer(const model_t *m, int i, const int8_t *image, int8_t *const *outs)
{
    const layer_t *l  = &m->layers[i];
    const int8_t  *a  = input_of(m, l->in0, l->in0_ch, image, outs);
    const int8_t  *w  = m->weight + l->w_off;
    const int32_t *bi = m->bias   + l->q_off;
    const uint16_t *m0 = m->m0    + l->q_off;
    const uint8_t  *sh = m->shift + l->q_off;
    int8_t *out = outs[i];

    switch (l->op) {
    case OP_CONV:    op_conv  (l, a, w, bi, m0, sh, out); break;
    case OP_DWCONV:  op_dwconv(l, a, w, bi, m0, sh, out); break;
    case OP_MAXPOOL: op_maxpool(l, a, out); break;
    case OP_CONCAT_SHUFFLE:
        op_concat_shuffle(l, a, input_of(m, l->in1, l->in1_ch, image, outs), out); break;
    case OP_ADD:
        op_add(l, a, input_of(m, l->in1, l->in1_ch, image, outs), out); break;
    }
}
