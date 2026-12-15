
% Classification using perceptron

% Reading apple images
A1=imread('apple_04.jpg');
A2=imread('apple_05.jpg');
A3=imread('apple_06.jpg');
A4=imread('apple_07.jpg');
A5=imread('apple_11.jpg');
A6=imread('apple_12.jpg');
A7=imread('apple_13.jpg');
A8=imread('apple_17.jpg');
A9=imread('apple_19.jpg');

% Reading pears images
P1=imread('pear_01.jpg');
P2=imread('pear_02.jpg');
P3=imread('pear_03.jpg');
P4=imread('pear_09.jpg');

% Calculate colour and roundness for apples

hsv_value_A1=spalva_color(A1);
metric_A1=apvalumas_roundness(A1);

hsv_value_A2=spalva_color(A2);
metric_A2=apvalumas_roundness(A2);

hsv_value_A3=spalva_color(A3);
metric_A3=apvalumas_roundness(A3);

hsv_value_A4=spalva_color(A4);
metric_A4=apvalumas_roundness(A4);

hsv_value_A5=spalva_color(A5);
metric_A5=apvalumas_roundness(A5);

hsv_value_A6=spalva_color(A6);
metric_A6=apvalumas_roundness(A6);

hsv_value_A7=spalva_color(A7);
metric_A7=apvalumas_roundness(A7);

hsv_value_A8=spalva_color(A8);
metric_A8=apvalumas_roundness(A8);

hsv_value_A9=spalva_color(A9);
metric_A9=apvalumas_roundness(A9);


% Calculate colour and roundness for pears

hsv_value_P1=spalva_color(P1);
metric_P1=apvalumas_roundness(P1);

hsv_value_P2=spalva_color(P2);
metric_P2=apvalumas_roundness(P2);

hsv_value_P3=spalva_color(P3);
metric_P3=apvalumas_roundness(P3);

hsv_value_P4=spalva_color(P4);
metric_P4=apvalumas_roundness(P4);


% Selecting features (3 apples and 2 pears)
% A1, A2, A3, P1, P2

x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P2];

x2=[metric_A1 metric_A2 metric_A3 metric_P1 metric_P2];

% Creating input matrix P
P=[x1;x2];

% Desired output vector
T=[1;1;1;-1;-1];


%% Train single perceptron with two inputs and one output

% Generate random initial weights and bias

w1 = randn(1);
w2 = randn(1);
b = randn(1);

% Learning rate
eta = 0.1;


%% Calculate initial outputs and errors

% First input
v1 = w1*P(1,1) + w2*P(2,1) + b;

if v1 > 0
    y = 1;
else
    y = -1;
end

e1 = T(1) - y;


% Second input
v2 = w1*P(1,2) + w2*P(2,2) + b;

if v2 > 0
    y = 1;
else
    y = -1;
end

e2 = T(2) - y;


% Third input
v3 = w1*P(1,3) + w2*P(2,3) + b;

if v3 > 0
    y = 1;
else
    y = -1;
end

e3 = T(3) - y;


% Fourth input
v4 = w1*P(1,4) + w2*P(2,4) + b;

if v4 > 0
    y = 1;
else
    y = -1;
end

e4 = T(4) - y;


% Fifth input
v5 = w1*P(1,5) + w2*P(2,5) + b;

if v5 > 0
    y = 1;
else
    y = -1;
end

e5 = T(5) - y;


% Calculate total error
e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);


%% Perceptron training algorithm

% Maximum number of training epochs
max_epochs = 10000;
epoch = 0;

while e ~= 0 && epoch < max_epochs

    epoch = epoch + 1;

    % Go through all 5 training examples

    for i = 1:5

        % Calculate weighted sum
        v = w1*P(1,i) + w2*P(2,i) + b;

        % Calculate perceptron output
        if v > 0
            y = 1;
        else
            y = -1;
        end

        % Calculate error for current example
        error = T(i) - y;

        % Update weights and bias
        w1 = w1 + eta*error*P(1,i);
        w2 = w2 + eta*error*P(2,i);
        b = b + eta*error;

    end


    % Test updated parameters on all 5 examples

    for i = 1:5

        % Calculate weighted sum
        v = w1*P(1,i) + w2*P(2,i) + b;

        % Calculate output
        if v > 0
            y = 1;
        else
            y = -1;
        end

        % Calculate errors
        if i == 1
            e1 = T(i) - y;
        elseif i == 2
            e2 = T(i) - y;
        elseif i == 3
            e3 = T(i) - y;
        elseif i == 4
            e4 = T(i) - y;
        else
            e5 = T(i) - y;
        end

    end

    % Calculate total error
    e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);

end


%% Display training results

disp('Training results:');

disp(['Final w1 = ', num2str(w1)]);
disp(['Final w2 = ', num2str(w2)]);
disp(['Final bias = ', num2str(b)]);

disp(['Total error = ', num2str(e)]);
disp(['Number of epochs = ', num2str(epoch)]);

if e == 0
    disp('Training completed successfully!');
else
    disp('Training did not reach zero error.');
    disp('The training data may not be linearly separable.');
end


%% Test classification of the 5 training examples

disp('Classification results:');

for i = 1:5

    v = w1*P(1,i) + w2*P(2,i) + b;

    if v > 0
        y = 1;
        fruit = 'Apple';
    else
        y = -1;
        fruit = 'Pear';
    end

    disp(['Image ', num2str(i), ...
        ': Predicted = ', fruit, ...
        ', Desired output = ', num2str(T(i))]);

end
