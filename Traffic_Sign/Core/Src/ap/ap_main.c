/*
 * ap_main.c
 *
 *  Created on: 2026. 12. 30.
 *      Author: kccistc
 */


/* include */
#include "ap_main.h"
#include "service/control.h"

/* define */

/* typedef */

/* variable declarations */

/* variable definitions */

/* function declarations */
static void ap_init(void);

/* function definitions */
void ap_main(void){
	ap_init();
	while(1){
		control_task();
	}
}

static void ap_init(void){
	control_init();
}


