using System.Security.Cryptography;
using System.Text;

namespace KnowledgeGraphMcp.Extensions;

public static class StringExtensions
{
    extension(string input)
    {
        public string ComputeSha256() =>
            Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(input)));
    }
}
