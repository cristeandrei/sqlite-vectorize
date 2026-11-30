using System.Security.Cryptography;
using System.Text;

internal static class StringExtensions
{
    extension(string input)
    {
        public string ComputeSha256() =>
            Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(input)));
    }
}
