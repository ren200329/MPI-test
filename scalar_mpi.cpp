#include <mpi.h>
#include <iostream>
#include <vector>

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);

    int size, rank;
    MPI_Comm_size(MPI_COMM_WORLD, &size);  
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);  

    const int N = 16; // размер векторов (можно менять)

    std::vector<double> A;
    std::vector<double> B;

    int local_n = N / size;  

    std::vector<double> local_A(local_n);
    std::vector<double> local_B(local_n);

    if (rank == 0)
    {
        A.resize(N);
        B.resize(N);

        for (int i = 0; i < N; i++)
        {
            A[i] = i + 1;
            B[i] = i + 1;
        }
    }

    MPI_Scatter(A.data(), local_n, MPI_DOUBLE,
                local_A.data(), local_n, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    MPI_Scatter(B.data(), local_n, MPI_DOUBLE,
                local_B.data(), local_n, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    double local_sum = 0.0;
    for (int i = 0; i < local_n; i++)
    {
        local_sum += local_A[i] * local_B[i];
    }

    double global_sum = 0.0;
    MPI_Reduce(&local_sum, &global_sum, 1,
               MPI_DOUBLE, MPI_SUM,
               0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        std::cout << "scalar sum = "
                  << global_sum << std::endl;
    }

    MPI_Final();
    return 0;
}
