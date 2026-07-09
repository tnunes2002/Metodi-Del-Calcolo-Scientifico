% file to check convergence for different quadrature formulas
clear all, close all, clc
format long

f=inline('sin(x)'); N=10; a=0; b=pi/4;

int_esatto=1-sqrt(2)/2;

for j=1:N
    j
    punto=punto_medio_composito(a,b,f,j);
    trap=trapezi_composito(a,b,f,j);
    CS=Cavalieri_Simpson_composito(a,b,f,j);
    err_medio(j)             = abs(int_esatto - punto);
    err_trapezi(j)           = abs(int_esatto - trap);
    err_Cavalieri_Simpson(j) = abs(int_esatto - CS);
end

loglog([1:N],err_medio,'r', [1:N],err_trapezi, 'b', [1:N], err_Cavalieri_Simpson,'m');
legend('p.to medio','trapezi','CS','Location','NorthEast');
xlabel('number of intervals');
ylabel('error of the quadrature formula')