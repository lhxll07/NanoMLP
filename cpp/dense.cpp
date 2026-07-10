#include "dense.h"

Matrix Dense::forward(const Matrix& x){
    input = x;
    return w * x + b;
}

Matrix Dense::backward(const Matrix& dz, float lr){
    Matrix dw = dz * input.transpose();
    Matrix db = dz;
    Matrix dx = w.transpose() * dz;
    w = w - dw * lr;
    b = b - db * lr;
    return dx;
}

const Matrix& Dense::get_w() const{
    return w;
}

const Matrix& Dense::get_b() const{
    return b;
}

Matrix Relu::forward(const Matrix& x){
    input = x;
    return x.relu();
}

Matrix Relu::backward(const Matrix& da){
    return da.ch(input.drelu());
}
