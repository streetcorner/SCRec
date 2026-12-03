"""HiPPR push kernels. PowerPush/SOR reference: https://github.com/ccczhen/AccPPR"""

import numpy as np
from numba import jit


@jit(nopython=True)
def _power_push_sor_1(indptr_1, indices_1, degree_1, cliqueNum, s, eps, alpha, omega):
    n = cliqueNum[0]
    m = cliqueNum[1]
    if degree_1[s] == 0 or (
        degree_1[s] == 1 and indices_1[indptr_1[s] : indptr_1[s + 1]][0] == s
    ):
        gpr_vec_1 = np.zeros(n)
        return gpr_vec_1
    queue_size = n
    queue = np.zeros(queue_size, dtype=np.int64)
    front, rear = (np.int64(0), np.int64(1))
    gpr_vec_1, res = (np.zeros(queue_size), np.zeros(queue_size))
    switch_size = np.int64(queue_size / 4)
    queue[rear] = s
    q_mark = np.zeros(queue_size)
    q_mark[s] = 1
    res[s] = 1
    eps_cur = eps / indptr_1[-1]
    r_max = eps_cur / cliqueNum[1]
    r_sum = 1
    eps_vec = r_max * degree_1
    num_oper = 0.0
    l1_error = []
    num_oper_list = []
    step = 100000.0
    threshold = step
    while front != rear and rear - front <= switch_size:
        front = (front + 1) % queue_size
        u = queue[front]
        q_mark[u] = False
        if np.abs(res[u]) > eps_vec[u]:
            residual = omega * alpha * res[u]
            gpr_vec_1[u] += residual
            r_sum -= residual
            if degree_1[u] == 0:
                if front == rear:
                    rear = (rear + 1) % queue_size
                    queue[rear] = s
                continue
            increment = omega * (1.0 - alpha) * res[u] / degree_1[u]
            res[u] -= omega * res[u]
            num_oper += degree_1[u]
            if num_oper > threshold:
                l1_error.append(r_sum)
                num_oper_list.append(num_oper)
                threshold += step
                if threshold > 30000000.0:
                    step = 100000.0
            for v in indices_1[indptr_1[u] : indptr_1[u + 1]]:
                res[v] += increment
                if not q_mark[v]:
                    rear = (rear + 1) % queue_size
                    queue[rear] = v
                    q_mark[v] = True
    jump = False
    if r_sum <= eps_cur:
        jump = True
    num_epoch = 8
    r_max_prime1 = np.power(eps_cur, 2 / num_epoch)
    r_max_prime2 = np.power(eps_cur, 2 / num_epoch) / sum(degree_1)
    if not jump:
        for epoch in np.arange(1, num_epoch + 1):
            while r_sum > r_max_prime1:
                for u in range(queue_size):
                    if r_sum <= r_max_prime1:
                        jump = True
                        break
                    if np.abs(res[u]) > r_max_prime2 * degree_1[u]:
                        residual = omega * alpha * res[u]
                        gpr_vec_1[u] += residual
                        r_sum -= residual
                        if degree_1[u] == 0:
                            continue
                        increment = omega * (1.0 - alpha) * res[u] / degree_1[u]
                        res[u] -= omega * res[u]
                        num_oper += degree_1[u]
                        if num_oper > threshold:
                            l1_error.append(r_sum)
                            num_oper_list.append(num_oper)
                            threshold += step
                            if threshold > 30000000.0:
                                step = 100000.0
                        for index in indices_1[indptr_1[u] : indptr_1[u + 1]]:
                            res[index] += increment
    return gpr_vec_1


@jit(nopython=True)
def _power_push_sor_2(
    indptr_2,
    indices_2,
    degree_2,
    indptr_2_T,
    indices_2_T,
    cliqueNum,
    s,
    eps,
    alpha,
    omega,
):
    if degree_2[s] == 0 or (
        degree_2[s] == 1 and indices_2[indptr_2[s] : indptr_2[s + 1]][0] == s
    ):
        gpr_vec_2 = np.zeros(cliqueNum[0])
        return gpr_vec_2
    n = cliqueNum[0]
    m = cliqueNum[1]
    queue_size = n + cliqueNum[2]
    high_degree = np.array([2 + 1] * cliqueNum[2], dtype=np.int64)
    degree_2 = np.concatenate((degree_2, high_degree))
    queue = np.zeros(queue_size, dtype=np.int64)
    front, rear = (np.int64(0), np.int64(1))
    gpr_vec_2, res = (np.zeros(queue_size), np.zeros(queue_size))
    switch_size = np.int64(queue_size / 4)
    queue[rear] = s
    q_mark = np.zeros(queue_size)
    q_mark[s] = 1
    res[s] = 1
    eps_cur = eps / indptr_2[-1]
    r_max = eps_cur / cliqueNum[2]
    r_sum = 1
    eps_vec = r_max * degree_2
    num_oper = 0.0
    l1_error = []
    num_oper_list = []
    step = 100000.0
    threshold = step
    while front != rear and rear - front <= switch_size:
        front = (front + 1) % queue_size
        u = queue[front]
        if not u >= n:
            q_mark[u] = False
        if np.abs(res[u]) > eps_vec[u]:
            residual = omega * alpha * res[u]
            gpr_vec_2[u] += residual
            r_sum -= residual
            if degree_2[u] == 0:
                if front == rear:
                    rear = (rear + 1) % queue_size
                    queue[rear] = s
                continue
            increment = omega * (1.0 - alpha) * res[u] / degree_2[u]
            res[u] -= omega * res[u]
            num_oper += degree_2[u]
            if num_oper > threshold:
                l1_error.append(r_sum)
                num_oper_list.append(num_oper)
                threshold += step
                if threshold > 30000000.0:
                    step = 100000.0
            if u >= n:
                u_real = u % n
                for v in indices_2_T[indptr_2_T[u_real] : indptr_2_T[u_real + 1]]:
                    res[v] += increment
                    if not q_mark[v]:
                        rear = (rear + 1) % queue_size
                        queue[rear] = v
                        q_mark[v] = True
            else:
                for v in indices_2[indptr_2[u] : indptr_2[u + 1]]:
                    v = n + v
                    res[v] += increment
                    if not q_mark[v]:
                        rear = (rear + 1) % queue_size
                        queue[rear] = v
                        q_mark[v] = True
    jump = False
    if r_sum <= eps_cur:
        jump = True
    num_epoch = 8
    r_max_prime1 = np.power(eps_cur, 2 / num_epoch)
    r_max_prime2 = np.power(eps_cur, 2 / num_epoch) / sum(degree_2)
    if not jump:
        for epoch in np.arange(1, num_epoch + 1):
            while r_sum > r_max_prime1:
                for u in range(queue_size):
                    if r_sum <= r_max_prime1:
                        jump = True
                        break
                    if np.abs(res[u]) > r_max_prime2 * degree_2[u]:
                        residual = omega * alpha * res[u]
                        gpr_vec_2[u] += residual
                        r_sum -= residual
                        if degree_2[u] == 0:
                            continue
                        increment = omega * (1.0 - alpha) * res[u] / degree_2[u]
                        res[u] -= omega * res[u]
                        num_oper += degree_2[u]
                        if num_oper > threshold:
                            l1_error.append(r_sum)
                            num_oper_list.append(num_oper)
                            threshold += step
                            if threshold > 30000000.0:
                                step = 100000.0
                        if u >= n:
                            u_real = u % n
                            for v in indices_2_T[
                                indptr_2_T[u_real] : indptr_2_T[u_real + 1]
                            ]:
                                res[v] += increment
                        else:
                            for index in indices_2[indptr_2[u] : indptr_2[u + 1]]:
                                index = index + n
                                res[index] += increment
    gpr_vec_2 = gpr_vec_2[:n]
    return gpr_vec_2


def power_push_sor(adj_matrix, cliqueNum, s, eps, alpha, omega=None, maxCliqueSize=2):
    if not omega:
        omega = 1.0 + ((1.0 - alpha) / (1.0 + np.sqrt(1 - (1.0 - alpha) ** 2.0))) ** 2
    cliqueNum = np.array(cliqueNum, dtype=np.int64)
    vec_num_op = {}
    indices_1 = adj_matrix[1].indices
    indptr_1 = adj_matrix[1].indptr
    degree_1 = np.int64(adj_matrix[1].sum(1).A.flatten())
    vec_num_op[1] = _power_push_sor_1(
        indptr_1, indices_1, degree_1, cliqueNum, s, eps, alpha, omega
    )
    if maxCliqueSize > 1:
        indices_2 = adj_matrix[2].indices
        indptr_2 = adj_matrix[2].indptr
        degree_2 = np.int64(adj_matrix[2].sum(1).A.flatten())
        adj_matrix_2_T = adj_matrix[2].transpose().tocsr()
        indices_2_T = adj_matrix_2_T.indices
        indptr_2_T = adj_matrix_2_T.indptr
        vec_num_op[2] = _power_push_sor_2(
            indptr_2,
            indices_2,
            degree_2,
            indptr_2_T,
            indices_2_T,
            cliqueNum,
            s,
            eps,
            alpha,
            omega,
        )
    return vec_num_op
