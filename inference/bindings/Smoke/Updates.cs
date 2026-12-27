using System.Net;
using System.Text;
using CraftZero;

internal sealed class Updates : HttpMessageHandler
{
    private readonly List<string> calls = [];
    private byte[] weights = [];
    private bool mirrorBroken;
    private bool corruptPrimary;

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken token)
    {
        var uri = request.RequestUri!;
        if (request.Headers.Authorization != null || uri.Scheme != "https") throw new Exception("Unexpected credentials or protocol");
        calls.Add(uri.Host);
        bool primary = uri.Host == "huggingface.co";
        if (!primary && uri.Host != "hf-mirror.com") throw new Exception("Unexpected source");
        bool manifest = uri.AbsolutePath.EndsWith("/manifest.json", StringComparison.Ordinal);
        if (primary && !corruptPrimary) throw new TaskCanceledException("Simulated timeout");
        var data = manifest ? File.ReadAllBytes(Path.Combine(AppContext.BaseDirectory, "manifest.json")) : weights;
        if (primary || mirrorBroken)
        {
            if (manifest)
                data = Encoding.UTF8.GetBytes(Encoding.UTF8.GetString(data).Replace("exit44_soup", "forged_soup"));
            else
                data = new byte[data.Length];
        }
        return Task.FromResult(new HttpResponseMessage(HttpStatusCode.OK) { Content = new ByteArrayContent(data) });
    }

    public static async Task Run(string file)
    {
        string dir = Directory.CreateTempSubdirectory("cz-updates-").FullName;
        try
        {
            var handler = new Updates { weights = File.ReadAllBytes(file) };
            using var client = new HttpClient(handler);
            var manager = new ModelUpdates(Path.Combine(dir, "missing"), dir, client);
            var expected = new[] { "huggingface.co", "hf-mirror.com", "huggingface.co", "hf-mirror.com" };
            var path = await manager.UpdateAsync();
            if (!handler.calls.SequenceEqual(expected) || manager.LocalPath() != path)
                throw new Exception("Mirror fallback failed");
            handler.calls.Clear();
            if (await manager.UpdateAsync() != path || handler.calls.Count > 0) throw new Exception("Cache miss");
            File.Delete(path);
            handler.corruptPrimary = true;
            if (await manager.UpdateAsync() != path || !handler.calls.SequenceEqual(expected))
                throw new Exception("Tampered primary accepted");
            handler.mirrorBroken = true;
            try
            {
                await manager.UpdateAsync(force: true);
                throw new Exception("Invalid signatures accepted");
            }
            catch (IOException) { }
            if (manager.LocalPath() != path || !File.ReadAllBytes(path).SequenceEqual(handler.weights))
                throw new Exception("Lost last good model");
            var offline = new ModelUpdates(file, dir, client);
            File.WriteAllBytes(path, [0]);
            if (offline.LocalPath() != file) throw new Exception("Corrupt cached weights accepted");
            Console.WriteLine("OK, timeout, mirror, bad signature, bad weights and offline fallback");
        }
        finally { Directory.Delete(dir, true); }
    }
}
