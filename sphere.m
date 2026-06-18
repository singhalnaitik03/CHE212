clc; clear; close all;

data = readmatrix('sphere_clean.xlsx');
T_exp_C = data(:,2);
t_exp   = (0:length(T_exp_C)-1)';

T_exp = T_exp_C + 273.15;

T_inf = 28 + 273.15;
T_i   = T_exp(1);

R = 0.05;
D = 2*R;

k_solid = 0.43;
rho = 1607;
Cp  = 1100;
alpha = k_solid / (rho * Cp);

%Tf  = (T_i + T_inf)/2;
Tf = T_i;
g    = 9.81;
beta = 1/Tf;
nu   = 1.5e-5;
Pr   = 0.7;
k_fluid = 0.026;

Gr = g * beta * (T_i - T_inf) * D^3 / nu^2;
Ra = Gr * Pr;

Nu = 2 + (0.589 * Ra^(1/4)) / (1 + (0.469/Pr)^(9/16))^(4/9);

h = Nu * k_fluid / D;
Bi = h * R / k_solid;

fun = @(lam) 1 - lam*cot(lam) - Bi;

% Roots using intervals
lambda = zeros(5,1);

lambda(1) = fzero(fun, [0.01, pi-0.01]);
lambda(2) = fzero(fun, [pi+0.01, 2*pi-0.01]);
lambda(3) = fzero(fun, [2*pi+0.01, 3*pi-0.01]);
lambda(4) = fzero(fun, [3*pi+0.01, 4*pi-0.01]);
lambda(5) = fzero(fun, [4*pi+0.01, 5*pi-0.01]);

% Coefficient function
A = @(lam) 4*(sin(lam) - lam.*cos(lam)) ./ (2*lam - sin(2*lam));

A_vals = A(lambda);

fprintf('\nRoots and coefficients:\n');
for i = 1:5
    fprintf('lambda%d = %.5f, A%d = %.5f\n', i, lambda(i), i, A_vals(i));
end

fprintf('Sum of A = %.5f\n', sum(A_vals));

Fo = alpha * t_exp / R^2;

theta_th = zeros(size(Fo));

for i = 1:5
    theta_th = theta_th + A_vals(i)*exp(-lambda(i)^2 * Fo);
end

T_th = T_inf + theta_th * (T_i - T_inf);

theta_exp = (T_exp - T_inf) ./ (T_i - T_inf);

figure;
plot(t_exp, T_exp_C, 'ro', 'MarkerSize', 3); hold on;
plot(t_exp, T_th - 273.15, 'b-', 'LineWidth', 2);
xlabel('Time (s)');
ylabel('Temperature (°C)');
legend('Experimental','5-term Theoretical');
grid on;

figure;
plot(t_exp, theta_exp, 'ro', 'MarkerSize', 3); hold on;
plot(t_exp, theta_th, 'b-', 'LineWidth', 2);
xlabel('Time (s)');
ylabel('\theta');
legend('Experimental','5-term Theoretical');
grid on;
fprintf('\nCALCULATED PARAMETERS\n');

fprintf('Nu        = %.4f\n', Nu);
fprintf('h         = %.4f W/m^2K\n', h);
fprintf('Bi        = %.5f\n', Bi);

fprintf('\n EIGENVALUES & COEFFICIENTS \n');

for i = 1:length(lambda)
    fprintf('lambda(%d) = %.5f    A(%d) = %.5f\n', ...
            i, lambda(i), i, A_vals(i));
end

fprintf('\nSum of A_n = %.5f\n', sum(A_vals));

fprintf('\n CHECKS \n');
fprintf('theta(0) ≈ %.5f (should be ≈ 1)\n', sum(A_vals));
fprintf('alpha     = %.5e m^2/s\n', alpha);
fprintf('Initial Temp = %.2f °C\n', T_i - 273.15);
fprintf('Ambient Temp = %.2f °C\n', T_inf - 273.15);
