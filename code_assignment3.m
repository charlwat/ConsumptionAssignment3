% Clear Parameters
clear;
clc;
rng(42);

% (a)

% Parameters
beta = 0.96; %Discount Factor
gamma = 3.5; %RRA parameter
r = 0.04; %Interest rate
rho = 0.92; % AR(1) parameter
sigma_e = 0.05; %std. +/- 3 form norm. dist.
num = 5; %number of employed income states
m = 3; % Tauchen method parameter
mu = 0; % mean of income process

% Unemployment
prob_unemployed = 0.05;
prob_employed = 0.75;

init_tol = 1e-9;
max_iter = 5000;

% Tauchen Call
[Y, P] = Tauchen(num, mu, rho, sigma_e, m); % AR(1) calculations w/ finite Markov

% Asset matrix
a_min = 0; % No borrowing allowed
a_max = 100; % Maximum amount of assets
a_num = 10000; % asset gridpoints
a_grid = linspace(a_min,  a_max, a_num); % <- lays out all possible asset states distributed amoung all different asset states.

% Employment in ascending order
[Y, order] = sort(Y(:), "ascend");
P=P(order, order);

% Unemp organization
num_aug = num+1;

p_zero = zeros(num_aug, num_aug); % 6x6 matrix
% Defines markov states for both unemployed and employed individuals
for i = 1:num
    p_zero(i, 1:num) = (1-prob_unemployed)*P(i, :);
    p_zero(i, num_aug)=prob_unemployed;
end
% Transition markov of individuals moving from unemployed into employment
% w/ probability equal to 75%. Or they can stay unemployed at 25%.
p_zero(num_aug, 1) = prob_employed;
p_zero(num_aug, num_aug)=1-prob_employed;

% exponentiate income creates a binary output 1=employed, 0=unemployed
exp_y = [exp(Y(:))' 0]; % 1x6 row after transposing

w_specif = repmat(a_grid', 1, num_aug)+repmat(exp_y, a_num, 1); %<- cash on hand at different wealth levels

c_1 = w_specif;
c_2 = zeros(a_num, num_aug);
current_iter = 0;
norm_c = inf;

while norm_c>init_tol && current_iter<max_iter
    for k=1:num_aug
        exp_mu = zeros(a_num, 1);
        
        for j=1:num_aug
            w_next = a_grid' + exp_y(j);

            c_next = interp1(w_specif(:, j), c_1(:, j), w_next, 'nearest', 'extrap');

            if gamma == 1
                prime_mu = 1./c_next;
            else
                prime_mu = c_next .^(-gamma);
            end
            exp_mu = exp_mu + p_zero(k, j)*prime_mu;
        end
        if gamma == 1
            c_init = 1./(beta*(1+r)*exp_mu);
        else
            c_init = (beta*(1+r)*exp_mu).^(-1/gamma);
        end
        w_init = a_grid'/(1+r) + c_init;
        w_sol = w_specif(:, k);
        c_sol = interp1(w_init, c_init, w_sol, "pchip", "extrap");

        w_min = w_init(1);
        bc = (w_sol<=w_min);
        c_sol(bc) = w_sol(bc);
        c_2(:, k) = c_sol;
    end
    
    norm_c = max(abs(c_2(:)-c_1(:)));
    c_1 = c_2;
    current_iter = current_iter+1;
end

fprintf('Convergence,%d max delta_c = %.2e\n', current_iter, norm_c);


% b Ploting

figure(1);
hold on;
grid on;
for k = 1:num_aug
    plot(w_specif(:, k), c_1(:, k), 'LineWidth', 1.3);
end
xlabel('CoH w');
ylabel('Consumption c(w,y');
legend(arrayfun(@(k) sprintf('Income state %d', k), 1:num_aug, 'UniformOutput', false), 'Location','north');
hold off;

% c Simulation w/ xcorr funct. to calculate correlogram with 4 lags on
% simulated inc. and consumption.
periods = 1000;
a_sim = zeros(periods+1, 1);
y_sim = zeros(periods, 1);
c_sim = zeros(periods, 1);
act_y_sim = zeros(periods, 1); % Where the binary outputs from part (a) w/ employemtn being exponentiated across all wealth levels.

markov_chain = dtmc(p_zero);
y_sim = simulate(markov_chain, periods); % period x 1 matrix aka 1000x1...

for t=1:periods
    income_sim(t) = exp_y(y_sim(t)); %<- current income level as a 1x1
    w_t = a_sim(t) + income_sim(t); %cash on hand simulated w/ exp(Y)
    c_t = interp1(w_specif(:, y_sim(t)), c_1(:, y_sim(t)), w_t, 'pchip', 'extrap'); %<- GPS analogy, mapping out consumption for current wealth level that is income specif.
    w_min = w_specif(1, y_sim(t)); % You're poor so you consume all of your income based on the borrowing constraint.
    if w_t <= w_min
        c_t = w_t;
    end

    c_sim(t) = c_t;
    a_sim(t+1) = (1+r)*(w_t - c_t);
end
% correlogram income(income_sim) vs consumption(c_sim), on 4 lags (captures
% income shocks against AR(1).
[corr_values, lags] = xcorr(income_sim, c_sim, 4, 'biased');
figure(2);
stem(lags, corr_values, 'filled');
grid on;
xlabel('Logs');
ylabel('Corr');
title('Corrlogs income(y) vs consumption(c) (4 lags)');

% d Use corrplot to plot correlogram.

data_matrix = [income_sim(:), c_sim(:)];
figure(3);
corrplot(data_matrix);

% E and F are on the PDF.