/* 직접 구현할 파일. TODO(...) 줄을 지우고 내용을 채운다.
 *
 * 추천 순서: maxpool -> concat_shuffle -> requant -> conv -> dwconv -> add
 * 하나 채울 때마다 make test 로 확인한다.
 */
#include "nn.h"

/* 누적값(INT32)을 INT8로 줄인다.
 *
 *   1. acc * m0           곱하면 32비트를 넘으므로 int64_t 사용
 *   2. 반올림하고 오른쪽으로 shift          (NPU 공통조건서 v1.1 4.1절)
 *   3. LeakyReLU: 음수만 (r * 13 + 64) >> 7. act == ACT_LEAKY 일 때만
 *   4. -128 ~ 127 로 자르기
 *
 * m0 == 0 인 채널이 27개 있다. 출력이 항상 0이면 정상이다.
 */
 // LEAKY의 가중치 0.1을 만들기 위한 곱/쉬프트 값
 #define LEAKY_M0 13
 #define LEAKY_SHIFT 7

 // int8_t의 최댓값과 최솟값 (stdint.h 제공)
//  #define INT8_MIN -128
//  #define INT8_MAX 127
int8_t requant(int32_t acc, uint16_t m0, uint8_t shift, int32_t act)
{
    // acc * m0 >> shift -> 실수곱 구현
    int64_t temp = (int64_t)acc * m0;
    temp = (temp + (1LL << (shift - 1))) >> shift;

    // leaky relu true: leaky relu로 반환
    if (act == ACT_LEAKY) {
        temp = (temp >= 0) ? temp : (temp * LEAKY_M0 + 64) >> LEAKY_SHIFT;
    }

    // 8bit 정수 표현범위 넘으면 자르기
    if (temp > INT8_MAX) temp = INT8_MAX;
    else if (temp < INT8_MIN) temp = INT8_MIN;

    return (int8_t) temp;
}

/* CONV: 입력 채널을 전부 합친다.
 *
 *   크기: in[in_c][in_h][in_w],  w[out_c][in_c][kernel][kernel],  out[out_c][out_h][out_w]
 *   bias, m0, shift 는 출력 채널마다 하나씩 -> bias[oc]
 *
 *   출력 한 칸 = requant(bias[oc] + 창 안의 (입력 x 가중치) 합계)
 *   창 시작 위치 = oy * stride - pad,  ox * stride - pad
 *   입력 바깥은 l->pad_val 로 본다 (카메라를 바로 받는 conv1은 -128, 나머지는 0)
 */
void op_conv(const layer_t *l, const int8_t *in, const int8_t *w, const int32_t *bias,
             const uint16_t *m0, const uint8_t *shift, int8_t *out)
{

    for (int oc=0;oc<l->out_c;oc++) {
        for (int oh=0;oh<l->out_h;oh++) {
            for (int ow=0;ow<l->out_w;ow++) {
                int temp = bias[oc];

                for (int ic=0;ic<l->in_c;ic++) {
                    for (int ky=0;ky<l->kernel;ky++) {
                        for (int kx=0;kx<l->kernel;kx++) {
                            int x, y;
                            x = ow * l->stride - l->pad + kx;
                            y = oh * l->stride - l->pad + ky;

                            int v = l->pad_val;      // 바깥이면 패딩 값 (카메라를 받는 conv1은 -128, 나머지는 0)
                            if (y >= 0 && y < l->in_h && x >= 0 && x < l->in_w)
                                v = in[AT(ic, y, x, l->in_h, l->in_w)];

                            temp += v * w[AT(oc * l->in_c + ic,ky,kx,l->kernel,l->kernel)];
                        }
                    }
                } 

                out[AT(oc,oh,ow,l->out_h,l->out_w)] = requant(temp, m0[oc], shift[oc], l->act);
            }
        }
    }

}

/* DWCONV: 채널마다 따로 계산한다.
 *
 *   크기: w[out_c][1][kernel][kernel]
 *   CONV에서 입력 채널 반복문을 없애고, 출력 oc번은 입력 oc번만 본다.
 */
void op_dwconv(const layer_t *l, const int8_t *in, const int8_t *w, const int32_t *bias,
               const uint16_t *m0, const uint8_t *shift, int8_t *out)
{
    for (int oc=0;oc<l->out_c;oc++) {
        for (int oh=0;oh<l->out_h;oh++) {
            for (int ow=0;ow<l->out_w;ow++) {
                int temp = bias[oc];

                for (int ky=0;ky<l->kernel;ky++) {
                    for (int kx=0;kx<l->kernel;kx++) {
                        int x, y;
                        x = ow * l->stride - l->pad + kx;
                        y = oh * l->stride - l->pad + ky;

                        if (y < 0 || y >= l->in_h || x < 0 || x >= l->in_w) continue;

                        temp += in[AT(oc, y, x, l->in_h, l->in_w)] * w[AT(oc,ky,kx,l->kernel,l->kernel)];
                    }
                } 

                out[AT(oc,oh,ow,l->out_h,l->out_w)] = requant(temp, m0[oc], shift[oc], l->act);
            }
        }
    }
}

/* MAXPOOL: 창 안의 최댓값.
 *
 *   입력 바깥은 0이 아니라 l->pad_val(-128)이다. 0으로 보면 음수 입력에서 틀린다.
 */
void op_maxpool(const layer_t *l, const int8_t *in, int8_t *out)
{
    for (int oc=0;oc<l->out_c;oc++) {
        for (int oh=0;oh<l->out_h;oh++) {
            for (int ow=0;ow<l->out_w;ow++) {
                int mx = -128;

                for (int ky=0;ky<l->kernel;ky++) {
                    for (int kx=0;kx<l->kernel;kx++) {
                        int x, y, cur;
                        x = ow * l->stride - l->pad + kx;
                        y = oh * l->stride - l->pad + ky;
                        
                        if (y < 0 || y >= l->in_h || x < 0 || x >= l->in_w) continue;
                        cur = in[AT(oc, y, x, l->in_h, l->in_w)];
                        
                        mx = (mx < cur) ? cur:mx;
                    }
                } 

                out[AT(oc,oh,ow,l->out_h,l->out_w)] = mx;
            }
        }
    }
}

/* CONCAT_SHUFFLE: 번갈아 끼우기.
 *
 *   out 채널 순서 = a0, b0, a1, b1, ...
 *   a와 b의 채널 수는 각각 out_c / 2
 *   "앞 24ch", "뒤 24ch" 자르기는 nn.c 가 이미 처리해서 넘겨준다.
 */
void op_concat_shuffle(const layer_t *l, const int8_t *a, const int8_t *b, int8_t *out)
{
    for (int oc=0;oc<l->out_c;oc++) {
        int layer_num = oc/2;

        const int8_t* target = a;
        if (oc%2 == 1) target = b;

        for (int oh=0;oh<l->out_h;oh++) {
            for (int ow=0;ow<l->out_w;ow++) {
                out[AT(oc,oh,ow,l->out_h,l->out_w)] = target[AT(layer_num,oh,ow,l->out_h,l->out_w)];
            }
        }
    }
}

/* ADD: b의 크기를 맞춘 뒤 같은 채널, 같은 자리끼리 더한다.
 *
 *   a 크기는 out과 같다. b 크기는 l->resize 에 따라 다르다.
 *     RESIZE_UP2   : b는 절반 크기, b[c][y/2][x/2] 를 읽는다
 *     RESIZE_DOWN2 : b는 2배 크기,  b[c][2*y][2*x] 를 읽는다
 *
 *   a와 b는 배율이 달라서 그냥 더하면 안 된다. a에 m1,s1 / b에 m2,s2 를 쓴다.
 *   각각 반올림하고 시프트한 뒤 더한다 (NPU 공통조건서 v1.1 4.2절)
 *   마지막에 -128 ~ 127 로 자른다.
 */
void op_add(const layer_t *l, const int8_t *a, const int8_t *b, int8_t *out)
{
    for (int oc=0;oc<l->out_c;oc++) {
        for (int oh=0;oh<l->out_h;oh++) {
            for (int ow=0;ow<l->out_w;ow++) {
                int b_val, a_val, sum;

                if (l->resize == RESIZE_UP2) b_val = b[AT(oc, oh/2, ow/2, l->out_h/2, l->out_w/2)];
                else if (l->resize == RESIZE_DOWN2) b_val = b[AT(oc, oh*2, ow*2, l->out_h*2, l->out_w*2)];
                else b_val = b[AT(oc, oh, ow, l->out_h, l->out_w)];

                a_val = a[AT(oc, oh,ow,l->out_h, l->out_w)];

                sum = ((a_val * l->m1 + (1LL << (l->s1 - 1))) >> l->s1) + ((b_val * l->m2 + (1LL << (l->s2 - 1))) >> l->s2);
                if (sum < -128) sum = -128;
                else if (sum > 127) sum = 127;

                out[AT(oc, oh,ow,l->out_h, l->out_w)] = sum;
            }
        }
    }
}
