/* NanoDet C 레퍼런스 - 공통 정의
 *
 * 메모리 안의 숫자판 순서: [채널][세로][가로]  -> 1차원 배열로 저장
 * (파일로 읽고 쓸 때만 main.c가 HWC [세로][가로][채널]로 바꾼다)
 * 가중치 저장 순서:       [출력채널][입력채널][세로][가로]
 */
#ifndef NN_H
#define NN_H
#include <stdint.h>

enum { OP_CONV, OP_DWCONV, OP_MAXPOOL, OP_CONCAT_SHUFFLE, OP_ADD };
enum { ACT_NONE, ACT_LEAKY };
enum { RESIZE_NONE, RESIZE_UP2, RESIZE_DOWN2 };   /* ADD의 두 번째 입력에만 사용 */

/* CSV 한 줄 = layer_t 하나. 전부 int32라서 PC와 ARM에서 배치가 같다. */
typedef struct {
    int32_t idx, op, act;
    int32_t in0, in0_ch, in0_c;   /* 첫 번째 입력: 층 번호(-1=영상), 시작 채널, 채널 수 */
    int32_t in1, in1_ch, in1_c;   /* 두 번째 입력: CONCAT, ADD만 사용 */
    int32_t resize;
    int32_t kernel, stride, pad, pad_val;
    int32_t in_c, in_h, in_w;
    int32_t out_c, out_h, out_w;
    int32_t w_off, q_off;         /* 가중치 / (bias, m0, shift) 시작 위치 */
    int32_t m1, s1, m2, s2;       /* ADD 전용 배율 */
    char    name[24];
} layer_t;

typedef struct {
    int32_t         n_layers;
    const layer_t  *layers;
    const int32_t  *bias;
    const uint16_t *m0;
    const uint8_t  *shift;
    const int8_t   *weight;
} model_t;

/* [c][y][x] 위치를 1차원 번호로 바꾼다 */
#define AT(c, y, x, H, W)  (((c) * (H) + (y)) * (W) + (x))

/* ---- ops.c : 직접 구현할 함수 6개 ---- */
int8_t requant(int32_t acc, uint16_t m0, uint8_t shift, int32_t act);
void op_conv  (const layer_t *l, const int8_t *in, const int8_t *w, const int32_t *bias,
               const uint16_t *m0, const uint8_t *shift, int8_t *out);
void op_dwconv(const layer_t *l, const int8_t *in, const int8_t *w, const int32_t *bias,
               const uint16_t *m0, const uint8_t *shift, int8_t *out);
void op_maxpool       (const layer_t *l, const int8_t *in, int8_t *out);
void op_concat_shuffle(const layer_t *l, const int8_t *a, const int8_t *b, int8_t *out);
void op_add           (const layer_t *l, const int8_t *a, const int8_t *b, int8_t *out);

/* ---- nn.c : 완성됨 ---- */
extern const char *nn_todo;       /* 아직 구현 안 된 함수를 만나면 그 이름이 들어간다 */
#define TODO(func)  (nn_todo = (func))

int  nn_load(model_t *m, const void *buf, uint32_t size);           /* 0 = 성공 */
void nn_run_layer(const model_t *m, int i, const int8_t *image, int8_t *const *outs);
#endif
