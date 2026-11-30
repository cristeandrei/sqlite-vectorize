namespace KnowledgeGraphMcp.Extensions;

public static class FloatExtensions
{
    extension(float[]? floats)
    {
        public bool FloatsEqual(float[]? other)
        {
            if (ReferenceEquals(floats, other))
                return true;
            if (floats is null || other is null || floats.Length != other.Length)
                return false;
            return floats.AsSpan().SequenceEqual(other.AsSpan());
        }
    }

    extension(float[] floats)
    {
        public byte[] FloatsToBytes()
        {
            var bytes = new byte[floats.Length * sizeof(float)];
            Buffer.BlockCopy(floats, 0, bytes, 0, bytes.Length);
            return bytes;
        }

        public int FloatsHashCode()
        {
            var hash = new HashCode();
            for (int i = 0; i < floats.Length; i++)
                hash.Add(floats[i]);
            return hash.ToHashCode();
        }
    }
}
