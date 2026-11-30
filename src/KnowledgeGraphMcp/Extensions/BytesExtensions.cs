namespace KnowledgeGraphMcp.Extensions;

public static class BytesExtensions
{
    extension(byte[] bytes)
    {
        public float[] BytesToFloats()
        {
            var floats = new float[bytes.Length / sizeof(float)];
            Buffer.BlockCopy(bytes, 0, floats, 0, bytes.Length);
            return floats;
        }
    }
}
