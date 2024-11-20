

\section{Computational Tools and Implementation}
\label{app:computational}

\subsection{Core Algorithms}
\label{app:core-algorithms}

\subsection{Information Flow Quantification}
\label{app:info-flow}

At the heart of DMB analysis is the quantification of information flow. We implement this using mutual information (MI) calculations based on the Kraskov-Stögbauer-Grassberger (KSG) estimator \cite{kraskov2004estimating}.

\begin{algorithm}
\caption{Mutual Information Calculation}
\begin{algorithmic}[1]
\Procedure{MutualInformation}{$X$, $Y$, $k$}
    \State $N \gets \text{length}(X)$
    \State $\text{joint\_space} \gets \text{concatenate}(X, Y)$
    \State $\text{distances} \gets \text{kNearestNeighbors}(\text{joint\_space}, k)$
    \State $n_x \gets \text{countPointsWithin}(X, \text{distances})$
    \State $n_y \gets \text{countPointsWithin}(Y, \text{distances})$
    \State $MI \gets \psi(k) - \text{mean}(\psi(n_x + 1) + \psi(n_y + 1)) + \psi(N)$
    \State \Return $\max(0, MI)$
\EndProcedure
\end{algorithmic}
\end{algorithm}

The computational complexity of this algorithm is $O(kN \log N)$ for $N$ data points.

\subsection{Dysfunction Index Calculation}
\label{app:dysfunction-calc}

The dysfunction index $\psi(t)$ is calculated as:

\begin{equation}
\psi(t) = \frac{I(X(t); S \setminus (X(t) \cup B(t)))}{H(X(t))}
\end{equation}

where $I(\cdot;\cdot)$ is the mutual information and $H(\cdot)$ is the entropy.

\subsubsection{Adaptive Perturbation Design}
\label{app:adaptive-design}

Adaptive perturbations are designed using a gradient descent optimization:

\begin{equation}
u(t) = -K(t)\nabla F(x(t))
\end{equation}

where $K(t)$ is an adaptive gain matrix updated based on the recovery metric $R(t)$:

\begin{equation}
\frac{dK}{dt} = \alpha(1 - R(t))K(t)
\end{equation}
