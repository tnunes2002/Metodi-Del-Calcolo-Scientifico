% file to check quadrature formulas on highly oscillating function
clear all, close all, clc
format long

f=inline('sin(500*x)'); N=250; a=0; b=pi/4;

int_esatto=-(1/500)*(cos(500*(pi/4))-1);

for j=1:N
    j
    punto(j) = punto_medio_composito(a,b,f,j);
    trap(j)  = trapezi_composito(a,b,f,j);
    CS(j)    = Cavalieri_Simpson_composito(a,b,f,j);   
    err_medio(j)             = abs(int_esatto - punto(j));
    err_trapezi(j)           = abs(int_esatto - trap(j));
    err_Cavalieri_Simpson(j) = abs(int_esatto - CS(j));
end

loglog([1:N],err_medio,'r', [1:N],err_trapezi, 'bd-', [1:N], err_Cavalieri_Simpson,'m*-');
legend('p.to medio','trapezi','CS','Location','SouthWest');
xlabel('number of intervals');
ylabel('error of the quadrature formula')