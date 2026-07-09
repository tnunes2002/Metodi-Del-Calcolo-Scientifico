%% midpoint rule su intervallo [a,b] per la funzione f

function [I]=punto_medio(a,b,f)

I=(b-a)*f((a+b)/2);

return