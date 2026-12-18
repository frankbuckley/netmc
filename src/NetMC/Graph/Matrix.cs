namespace NetMC;

/// <summary>A fixed table of numbers, such as the predictors in a regression, with a row for each observation.</summary>
public sealed class Matrix
{
    // Row by row, so that a row is contiguous in memory.
    private readonly double[] _values;

    /// <summary>Creates a matrix from a copy of <paramref name="values"/>.</summary>
    public Matrix(double[,] values)
        : this(values?.GetLength(0) ?? throw new ArgumentNullException(nameof(values)), values.GetLength(1))
    {
        for (var row = 0; row < Rows; row++)
        {
            for (var column = 0; column < Columns; column++)
            {
                _values[(row * Columns) + column] = values[row, column];
            }
        }
    }

    /// <summary>Creates a matrix of zeros for the library to fill in through <see cref="MutableRow"/>.</summary>
    internal Matrix(int rows, int columns)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(rows, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(columns, 1);
        (Rows, Columns) = (rows, columns);
        _values = new double[checked(rows * columns)];
    }

    /// <summary>The number of rows.</summary>
    public int Rows { get; }

    /// <summary>The number of columns.</summary>
    public int Columns { get; }

    /// <summary>The numbers in one row.</summary>
    public ReadOnlySpan<double> Row(int row) => MutableRow(row);

    internal Span<double> MutableRow(int row)
    {
        // Check before multiplying. An invalid row can otherwise wrap to a valid offset.
        ArgumentOutOfRangeException.ThrowIfNegative(row);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(row, Rows);
        return _values.AsSpan(row * Columns, Columns);
    }
}
