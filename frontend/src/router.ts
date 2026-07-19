

export type RouteHandler = (params?: Record<string, string>) => Promise<void> | void;

interface Route {
  pattern: RegExp;
  handler: RouteHandler;
  paramNames: string[];
}

const routes: Route[] = [];

export function registerRoute(path: string, handler: RouteHandler): void {
  const paramNames: string[] = [];
  const regexStr = path.replace(/:(\w+)/g, (_, name) => {
    paramNames.push(name);
    return '([^/]+)';
  });
  routes.push({
    pattern: new RegExp(`^${regexStr}$`),
    handler,
    paramNames,
  });
}

export function navigate(path: string): void {
  window.location.hash = path;
}

export function currentPath(): string {
  return window.location.hash.slice(1) || '/';
}

export function startRouter(): void {
  const resolve = () => {
    const path = currentPath();
    for (const route of routes) {
      const match = path.match(route.pattern);
      if (match) {
        const params: Record<string, string> = {};
        route.paramNames.forEach((name, i) => {
          params[name] = match[i + 1];
        });
        route.handler(params);
        return;
      }
    }
    if (path !== '/') {
      navigate('/');
    }
  };

  window.addEventListener('hashchange', resolve);
  resolve();
}
