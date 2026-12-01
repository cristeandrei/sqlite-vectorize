public static class ModelDownloader
{
    public static async Task DownloadModelDependencies(
        string ModelDirectory,
        string ModelUrl,
        string ModelPath,
        string VocabUrl,
        string VocabPath,
        CancellationToken cancellationToken
    )
    {
        Directory.CreateDirectory(ModelDirectory);

        using var httpClient = new HttpClient();
        await EnsureFileDownloadedAsync(httpClient, ModelUrl, ModelPath, cancellationToken);
        await EnsureFileDownloadedAsync(httpClient, VocabUrl, VocabPath, cancellationToken);
    }

    private static async Task EnsureFileDownloadedAsync(
        HttpClient httpClient,
        string url,
        string destinationPath,
        CancellationToken cancellationToken
    )
    {
        if (File.Exists(destinationPath))
            return;

        string tempPath = destinationPath + ".tmp";

        using var response = await httpClient.GetAsync(
            url,
            HttpCompletionOption.ResponseHeadersRead,
            cancellationToken
        );
        response.EnsureSuccessStatusCode();

        await using (
            var downloadStream = await response.Content.ReadAsStreamAsync(cancellationToken)
        )
        await using (var fileStream = File.Create(tempPath))
        {
            await downloadStream.CopyToAsync(fileStream, cancellationToken);
        }

        File.Move(tempPath, destinationPath, overwrite: true);
    }
}
