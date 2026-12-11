import numpy as np

target = np.random.uniform(0, 10, size = 2)
T = 100
lr_w = 1e-4
lr_x = 0.01
n = 4
w = [np.random.uniform(0.5,1.5) for _ in range(n)]

def error(x, v):
    return v - x

while T > 99:
    # initialize
    x = [np.random.uniform(1,10, size=2) for _ in range(n)]
    zero = np.zeros(2)
    v = [zero] + [x[i] * w[i] for i in range(n - 1)]
    e = [zero] + [error(x[i + 1], v[i]) for i in range(n - 1)] + [zero]
    
    #predictive
    for iteration in range(100):
        for i in range(1,n):
            x[i] -= (e[i] - e[i+1] * w[i]) * lr_x
            v = [zero] + [x[i] * w[i] for i in range(n-1)]
            e = [zero] +[error(x[i+1], v[i]) for i in range(n-1)] + [zero]

        print(f"-----the {iteration}th time-----")
        for i in range(1,n):
            print(f"{i} is:")    
            print(x[i][0], v[i][0])
            print(x[i][1], v[i][1])
        

    #training
    for iteration in range(100):
        x[n-1] = target
        for i in range(1,n-1):
            x[i] -= (e[i] - e[i+1] * w[i]) * lr_x
            v = [zero] + [x[i] * w[i] for i in range(n-1)]
            e = [zero] +[error(x[i+1], v[i]) for i in range(n-1)] + [zero]
    #update w
    #e = [zero] +[error(x[i+1], v[i]) for i in range(n-1)] + [zero]
    for i in range(n-1):
        w[i] += (e[i+1] * x[i]) * lr_w
    
    T -= 1


