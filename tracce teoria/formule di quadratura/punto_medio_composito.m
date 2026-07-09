%% midpoint rule composita su intervallo [a,b] per la funzione f con N+1 nodi

function [I]=punto_medio_composito(a,b,f,N)

H=(b-a)/N;
I=0;

for j=1:N
    a1=a+(j-1)*H;
    b1=a +j*H;
    I=I+punto_medio(a1,b1,f);
end

return