#include <iostream>
static const int benchmark_output_precision = []() { std::cout.precision(10); return 0; }();
