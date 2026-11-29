// Stand-ins for the clock functions in Box2D, which get swapped in by the linker. See the note on
// EVODEV_BOX2D_TIMERS in the top level CMakeLists.txt for why, and for what stops working.
//
// These get compiled in to the Box2D library, and the linker's --wrap option then sends every call
// that Box2D makes to b2GetTicks() over to __wrap_b2GetTicks(), and likewise for the other two.

#include <stdint.h>

uint64_t __wrap_b2GetTicks( void );
float __wrap_b2GetMilliseconds( uint64_t ticks );
float __wrap_b2GetMillisecondsAndReset( uint64_t* ticks );

uint64_t __wrap_b2GetTicks( void )
{
	return 0;
}

float __wrap_b2GetMilliseconds( uint64_t ticks )
{
	(void)ticks;

	return 0;
}

float __wrap_b2GetMillisecondsAndReset( uint64_t* ticks )
{
	(void)ticks;

	return 0;
}
