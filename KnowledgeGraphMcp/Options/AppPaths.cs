namespace KnowledgeGraphMcp.Options;

public static class AppPaths
{
    public static string AppDataDirectory { get; } =
        Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData),
            "KnowledgeGraphMcp"
        );

    public static string ModelsDirectory { get; } = Path.Combine(AppDataDirectory, "models");
}
