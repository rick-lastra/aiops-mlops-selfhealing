targetScope = 'resourceGroup'

@description('Azure region for all resources.')
param location string = resourceGroup().location

@description('Short project prefix for resource naming.')
@minLength(3)
@maxLength(16)
param projectName string = 'selfhealing'

@description('Environment label (dev, staging, prod).')
param environment string = 'dev'

@description('Globally unique Azure Container Registry name (lowercase alphanumeric, 5-50 chars).')
param acrName string = replace('${projectName}${environment}acr', '-', '')

@description('Container image tag to deploy (commit SHA recommended, never latest).')
param imageTag string

@description('MLflow tracking URI reachable from the Container Apps.')
param mlflowTrackingUri string

@description('Prometheus query URL reachable from the Container Apps.')
param prometheusUrl string

@secure()
@description('Admin token protecting POST /admin/reload.')
param adminToken string

var namePrefix = '${projectName}-${environment}'
var acrPullRoleId = subscriptionResourceId(
  'Microsoft.Authorization/roleDefinitions',
  '7f951dda-4ed3-4680-a7ca-43fe172d538d'
)
var imageName = '${acr.properties.loginServer}/selfhealing-api:${imageTag}'

resource logAnalytics 'Microsoft.OperationalInsights/workspaces@2023-09-01' = {
  name: '${namePrefix}-logs'
  location: location
  properties: {
    sku: {
      name: 'PerGB2018'
    }
    retentionInDays: 30
  }
}

resource acr 'Microsoft.ContainerRegistry/registries@2023-11-01-preview' = {
  name: acrName
  location: location
  sku: {
    name: 'Basic'
  }
  properties: {
    adminUserEnabled: false
    publicNetworkAccess: 'Enabled'
  }
}

resource pullIdentity 'Microsoft.ManagedIdentity/userAssignedIdentities@2023-01-31' = {
  name: '${namePrefix}-pull-id'
  location: location
}

resource acrPullAssignment 'Microsoft.Authorization/roleAssignments@2022-04-01' = {
  name: guid(acr.id, pullIdentity.id, acrPullRoleId)
  scope: acr
  properties: {
    principalId: pullIdentity.properties.principalId
    principalType: 'ServicePrincipal'
    roleDefinitionId: acrPullRoleId
  }
}

resource env 'Microsoft.App/managedEnvironments@2024-03-01' = {
  name: '${namePrefix}-env'
  location: location
  properties: {
    appLogsConfiguration: {
      destination: 'log-analytics'
      logAnalyticsConfiguration: {
        customerId: logAnalytics.properties.customerId
        sharedKey: logAnalytics.listKeys().primarySharedKey
      }
    }
  }
}

resource apiApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${namePrefix}-api'
  location: location
  dependsOn: [acrPullAssignment]
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${pullIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: true
        targetPort: 8000
        transport: 'http'
      }
      secrets: [
        {
          name: 'admin-token'
          value: adminToken
        }
      ]
      registries: [
        {
          server: acr.properties.loginServer
          identity: pullIdentity.id
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'api'
          image: imageName
          resources: {
            cpu: json('0.5')
            memory: '1Gi'
          }
          env: [
            { name: 'MLFLOW_TRACKING_URI', value: mlflowTrackingUri }
            { name: 'PROMETHEUS_URL', value: prometheusUrl }
            { name: 'MODEL_NAME', value: 'bike-demand' }
            { name: 'MODEL_ALIAS', value: 'production' }
            { name: 'ADMIN_TOKEN', secretRef: 'admin-token' }
          ]
          probes: [
            {
              type: 'Liveness'
              httpGet: { path: '/health', port: 8000 }
              periodSeconds: 15
            }
            {
              type: 'Readiness'
              httpGet: { path: '/ready', port: 8000 }
              periodSeconds: 10
            }
          ]
        }
      ]
      scale: {
        minReplicas: 1
        maxReplicas: 3
      }
    }
  }
}

resource healerApp 'Microsoft.App/containerApps@2024-03-01' = {
  name: '${namePrefix}-healer'
  location: location
  dependsOn: [acrPullAssignment]
  identity: {
    type: 'UserAssigned'
    userAssignedIdentities: {
      '${pullIdentity.id}': {}
    }
  }
  properties: {
    managedEnvironmentId: env.id
    configuration: {
      activeRevisionsMode: 'Single'
      ingress: {
        external: false
        targetPort: 9100
        transport: 'http'
      }
      secrets: [
        {
          name: 'admin-token'
          value: adminToken
        }
      ]
      registries: [
        {
          server: acr.properties.loginServer
          identity: pullIdentity.id
        }
      ]
    }
    template: {
      containers: [
        {
          name: 'healer'
          image: imageName
          command: [
            'uv'
            'run'
            '--no-dev'
            'python'
            'scripts/run_healer.py'
            '--config'
            'configs/healing.yaml'
            '--metrics-port'
            '9100'
          ]
          resources: {
            cpu: json('0.25')
            memory: '0.5Gi'
          }
          env: [
            { name: 'API_URL', value: 'https://${apiApp.properties.configuration.ingress.fqdn}' }
            { name: 'MLFLOW_TRACKING_URI', value: mlflowTrackingUri }
            { name: 'PROMETHEUS_URL', value: prometheusUrl }
            { name: 'MODEL_NAME', value: 'bike-demand' }
            { name: 'MODEL_ALIAS', value: 'production' }
            { name: 'ADMIN_TOKEN', secretRef: 'admin-token' }
          ]
        }
      ]
      scale: {
        minReplicas: 1
        maxReplicas: 1
      }
    }
  }
}

output apiUrl string = 'https://${apiApp.properties.configuration.ingress.fqdn}'
output acrLoginServer string = acr.properties.loginServer
